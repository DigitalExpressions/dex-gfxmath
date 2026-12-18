0000000000000000 <dex_ctor_xyzw_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0xfc <dex_ctor_xyzw_Quatf8_independent+0xfc>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_ctor_xyzw_Quatf8_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0xc4 <dex_ctor_xyzw_Quatf8_independent+0xc4>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0xe0
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0xe0]
      3a:      	vmovaps	ymm1, ymmword ptr [rcx + r10 - 0xc0]
      44:      	vmovaps	ymm2, ymmword ptr [rcx + r10 - 0xa0]
      4e:      	vmovaps	ymm3, ymmword ptr [rcx + r10 - 0x80]
      55:      	vmovaps	ymmword ptr [rdx + r10 - 0xe0], ymm3
      5f:      	vmovaps	ymmword ptr [rdx + r10 - 0xc0], ymm2
      69:      	vmovaps	ymmword ptr [rdx + r10 - 0xa0], ymm1
      73:      	vmovaps	ymmword ptr [rdx + r10 - 0x80], ymm0
      7a:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x60]
      81:      	vmovaps	ymm1, ymmword ptr [rcx + r10 - 0x40]
      88:      	vmovaps	ymm2, ymmword ptr [rcx + r10 - 0x20]
      8f:      	vmovaps	ymm3, ymmword ptr [rcx + r10]
      95:      	vmovaps	ymmword ptr [rdx + r10 - 0x60], ymm3
      9c:      	vmovaps	ymmword ptr [rdx + r10 - 0x40], ymm2
      a3:      	vmovaps	ymmword ptr [rdx + r10 - 0x20], ymm1
      aa:      	vmovaps	ymmword ptr [rdx + r10], ymm0
      b0:      	add	rax, 0x2
      b4:      	add	r10, 0x100
      bb:      	cmp	r9, rax
      be:      	jne	0x30 <dex_ctor_xyzw_Quatf8_independent+0x30>
      c4:      	test	r8b, 0x1
      c8:      	je	0xfc <dex_ctor_xyzw_Quatf8_independent+0xfc>
      ca:      	shl	rax, 0x7
      ce:      	vmovaps	ymm0, ymmword ptr [rcx + rax]
      d3:      	vmovaps	ymm1, ymmword ptr [rcx + rax + 0x20]
      d9:      	vmovaps	ymm2, ymmword ptr [rcx + rax + 0x40]
      df:      	vmovaps	ymm3, ymmword ptr [rcx + rax + 0x60]
      e5:      	vmovaps	ymmword ptr [rdx + rax], ymm3
      ea:      	vmovaps	ymmword ptr [rdx + rax + 0x20], ymm2
      f0:      	vmovaps	ymmword ptr [rdx + rax + 0x40], ymm1
      f6:      	vmovaps	ymmword ptr [rdx + rax + 0x60], ymm0
      fc:      	vzeroupper
      ff:      	ret

0000000000000000 <mag_ctor_xyzw_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x19b <mag_ctor_xyzw_Quatf8_independent+0x19b>
       9:      	mov	eax, 0x7c
       e:      	nop
      10:      	vmovss	xmm0, dword ptr [rcx + rax - 0x1c]
      16:      	vmovss	xmm1, dword ptr [rcx + rax - 0x3c]
      1c:      	vmovss	xmm2, dword ptr [rcx + rax - 0x7c]
      22:      	vmovss	xmm3, dword ptr [rcx + rax - 0x5c]
      28:      	vmovss	dword ptr [rdx + rax - 0x7c], xmm0
      2e:      	vmovss	dword ptr [rdx + rax - 0x78], xmm1
      34:      	vmovss	dword ptr [rdx + rax - 0x74], xmm3
      3a:      	vmovss	dword ptr [rdx + rax - 0x70], xmm2
      40:      	vmovss	xmm0, dword ptr [rcx + rax - 0x18]
      46:      	vmovss	xmm1, dword ptr [rcx + rax - 0x38]
      4c:      	vmovss	xmm2, dword ptr [rcx + rax - 0x78]
      52:      	vmovss	xmm3, dword ptr [rcx + rax - 0x58]
      58:      	vmovss	dword ptr [rdx + rax - 0x6c], xmm0
      5e:      	vmovss	dword ptr [rdx + rax - 0x68], xmm1
      64:      	vmovss	dword ptr [rdx + rax - 0x64], xmm3
      6a:      	vmovss	dword ptr [rdx + rax - 0x60], xmm2
      70:      	vmovss	xmm0, dword ptr [rcx + rax - 0x14]
      76:      	vmovss	xmm1, dword ptr [rcx + rax - 0x34]
      7c:      	vmovss	xmm2, dword ptr [rcx + rax - 0x74]
      82:      	vmovss	xmm3, dword ptr [rcx + rax - 0x54]
      88:      	vmovss	dword ptr [rdx + rax - 0x5c], xmm0
      8e:      	vmovss	dword ptr [rdx + rax - 0x58], xmm1
      94:      	vmovss	dword ptr [rdx + rax - 0x54], xmm3
      9a:      	vmovss	dword ptr [rdx + rax - 0x50], xmm2
      a0:      	vmovss	xmm0, dword ptr [rcx + rax - 0x10]
      a6:      	vmovss	xmm1, dword ptr [rcx + rax - 0x30]
      ac:      	vmovss	xmm2, dword ptr [rcx + rax - 0x70]
      b2:      	vmovss	xmm3, dword ptr [rcx + rax - 0x50]
      b8:      	vmovss	dword ptr [rdx + rax - 0x4c], xmm0
      be:      	vmovss	dword ptr [rdx + rax - 0x48], xmm1
      c4:      	vmovss	dword ptr [rdx + rax - 0x44], xmm3
      ca:      	vmovss	dword ptr [rdx + rax - 0x40], xmm2
      d0:      	vmovss	xmm0, dword ptr [rcx + rax - 0xc]
      d6:      	vmovss	xmm1, dword ptr [rcx + rax - 0x2c]
      dc:      	vmovss	xmm2, dword ptr [rcx + rax - 0x6c]
      e2:      	vmovss	xmm3, dword ptr [rcx + rax - 0x4c]
      e8:      	vmovss	dword ptr [rdx + rax - 0x3c], xmm0
      ee:      	vmovss	dword ptr [rdx + rax - 0x38], xmm1
      f4:      	vmovss	dword ptr [rdx + rax - 0x34], xmm3
      fa:      	vmovss	dword ptr [rdx + rax - 0x30], xmm2
     100:      	vmovss	xmm0, dword ptr [rcx + rax - 0x8]
     106:      	vmovss	xmm1, dword ptr [rcx + rax - 0x28]
     10c:      	vmovss	xmm2, dword ptr [rcx + rax - 0x68]
     112:      	vmovss	xmm3, dword ptr [rcx + rax - 0x48]
     118:      	vmovss	dword ptr [rdx + rax - 0x2c], xmm0
     11e:      	vmovss	dword ptr [rdx + rax - 0x28], xmm1
     124:      	vmovss	dword ptr [rdx + rax - 0x24], xmm3
     12a:      	vmovss	dword ptr [rdx + rax - 0x20], xmm2
     130:      	vmovss	xmm0, dword ptr [rcx + rax - 0x4]
     136:      	vmovss	xmm1, dword ptr [rcx + rax - 0x24]
     13c:      	vmovss	xmm2, dword ptr [rcx + rax - 0x64]
     142:      	vmovss	xmm3, dword ptr [rcx + rax - 0x44]
     148:      	vmovss	dword ptr [rdx + rax - 0x1c], xmm0
     14e:      	vmovss	dword ptr [rdx + rax - 0x18], xmm1
     154:      	vmovss	dword ptr [rdx + rax - 0x14], xmm3
     15a:      	vmovss	dword ptr [rdx + rax - 0x10], xmm2
     160:      	vmovss	xmm0, dword ptr [rcx + rax]
     165:      	vmovss	xmm1, dword ptr [rcx + rax - 0x20]
     16b:      	vmovss	xmm2, dword ptr [rcx + rax - 0x60]
     171:      	vmovss	xmm3, dword ptr [rcx + rax - 0x40]
     177:      	vmovss	dword ptr [rdx + rax - 0xc], xmm0
     17d:      	vmovss	dword ptr [rdx + rax - 0x8], xmm1
     183:      	vmovss	dword ptr [rdx + rax - 0x4], xmm3
     189:      	vmovss	dword ptr [rdx + rax], xmm2
     18e:      	sub	rax, -0x80
     192:      	dec	r8
     195:      	jne	0x10 <mag_ctor_xyzw_Quatf8_independent+0x10>
     19b:      	ret

0000000000000000 <dex_ctor_copy_Quatf_independent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	test	r8, r8
       5:      	je	0x10d <dex_ctor_copy_Quatf_independent+0x10d>
       b:      	cmp	r8, 0x4
       f:      	jb	0x35 <dex_ctor_copy_Quatf_independent+0x35>
      11:      	mov	rax, r8
      14:      	shl	rax, 0x4
      18:      	lea	r9, [rdx + rax]
      1c:      	add	rax, rcx
      1f:      	cmp	rdx, rax
      22:      	setb	al
      25:      	cmp	rcx, r9
      28:      	setb	r9b
      2c:      	test	al, r9b
      2f:      	je	0xd2 <dex_ctor_copy_Quatf_independent+0xd2>
      35:      	xor	eax, eax
      37:      	mov	r10, r8
      3a:      	mov	r9, rax
      3d:      	and	r10, 0x3
      41:      	je	0x78 <dex_ctor_copy_Quatf_independent+0x78>
      43:      	mov	r9, rax
      46:      	shl	r9, 0x4
      4a:      	lea	r11, [rdx + r9]
      4e:      	add	r9, rcx
      51:      	mov	esi, r10d
      54:      	shl	esi, 0x4
      57:      	add	r10, rax
      5a:      	xor	edi, edi
      5c:      	nop	dword ptr [rax]
      60:      	vmovaps	xmm0, xmmword ptr [r9 + rdi]
      66:      	vmovaps	xmmword ptr [r11 + rdi], xmm0
      6c:      	add	rdi, 0x10
      70:      	cmp	rsi, rdi
      73:      	jne	0x60 <dex_ctor_copy_Quatf_independent+0x60>
      75:      	mov	r9, r10
      78:      	sub	rax, r8
      7b:      	cmp	rax, -0x4
      7f:      	ja	0x10d <dex_ctor_copy_Quatf_independent+0x10d>
      85:      	sub	r8, r9
      88:      	shl	r9, 0x4
      8c:      	add	r9, 0x30
      90:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x30]
      97:      	vmovaps	xmmword ptr [rdx + r9 - 0x30], xmm0
      9e:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x20]
      a5:      	vmovaps	xmmword ptr [rdx + r9 - 0x20], xmm0
      ac:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x10]
      b3:      	vmovaps	xmmword ptr [rdx + r9 - 0x10], xmm0
      ba:      	vmovaps	xmm0, xmmword ptr [rcx + r9]
      c0:      	vmovaps	xmmword ptr [rdx + r9], xmm0
      c6:      	add	r9, 0x40
      ca:      	add	r8, -0x4
      ce:      	jne	0x90 <dex_ctor_copy_Quatf_independent+0x90>
      d0:      	jmp	0x10d <dex_ctor_copy_Quatf_independent+0x10d>
      d2:      	mov	rax, r8
      d5:      	and	rax, -0x4
      d9:      	xor	r9d, r9d
      dc:      	mov	r10, rax
      df:      	nop
      e0:      	vmovups	ymm0, ymmword ptr [rcx + r9]
      e6:      	vmovups	ymm1, ymmword ptr [rcx + r9 + 0x20]
      ed:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm1
      f4:      	vmovups	ymmword ptr [rdx + r9], ymm0
      fa:      	add	r9, 0x40
      fe:      	add	r10, -0x4
     102:      	jne	0xe0 <dex_ctor_copy_Quatf_independent+0xe0>
     104:      	cmp	r8, rax
     107:      	jne	0x37 <dex_ctor_copy_Quatf_independent+0x37>
     10d:      	pop	rdi
     10e:      	pop	rsi
     10f:      	vzeroupper
     112:      	ret

0000000000000000 <mag_ctor_copy_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0xa5 <mag_ctor_copy_Quatf_independent+0xa5>
       9:      	mov	eax, r8d
       c:      	and	eax, 0x3
       f:      	cmp	r8, 0x4
      13:      	jae	0x1a <mag_ctor_copy_Quatf_independent+0x1a>
      15:      	xor	r9d, r9d
      18:      	jmp	0x73 <mag_ctor_copy_Quatf_independent+0x73>
      1a:      	and	r8, -0x4
      1e:      	mov	r10d, 0x30
      24:      	xor	r9d, r9d
      27:      	nop	word ptr [rax + rax]
      30:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x30]
      37:      	vmovups	xmmword ptr [rdx + r10 - 0x30], xmm0
      3e:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x20]
      45:      	vmovups	xmmword ptr [rdx + r10 - 0x20], xmm0
      4c:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x10]
      53:      	vmovups	xmmword ptr [rdx + r10 - 0x10], xmm0
      5a:      	vmovups	xmm0, xmmword ptr [rcx + r10]
      60:      	vmovups	xmmword ptr [rdx + r10], xmm0
      66:      	add	r9, 0x4
      6a:      	add	r10, 0x40
      6e:      	cmp	r8, r9
      71:      	jne	0x30 <mag_ctor_copy_Quatf_independent+0x30>
      73:      	test	rax, rax
      76:      	je	0xa5 <mag_ctor_copy_Quatf_independent+0xa5>
      78:      	shl	r9, 0x4
      7c:      	add	rdx, r9
      7f:      	add	rcx, r9
      82:      	shl	eax, 0x4
      85:      	xor	r8d, r8d
      88:      	nop	dword ptr [rax + rax]
      90:      	vmovups	xmm0, xmmword ptr [rcx + r8]
      96:      	vmovups	xmmword ptr [rdx + r8], xmm0
      9c:      	add	r8, 0x10
      a0:      	cmp	rax, r8
      a3:      	jne	0x90 <mag_ctor_copy_Quatf_independent+0x90>
      a5:      	ret

0000000000000000 <dex_normalize_Quatf8_independent>:
       0:      	sub	rsp, 0x48
       4:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      16:      	vmovaps	xmmword ptr [rsp], xmm6
      1b:      	test	r8, r8
      1e:      	je	0xb0 <dex_normalize_Quatf8_independent+0xb0>
      24:      	mov	eax, 0x60
      29:      	vbroadcastss	ymm0, dword ptr [rip] # 0x32 <dex_normalize_Quatf8_independent+0x32>
		000000000000002e:  IMAGE_REL_AMD64_REL32	__real@34000000
      32:      	vbroadcastss	ymm1, dword ptr [rip] # 0x3b <dex_normalize_Quatf8_independent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3f800000
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovaps	ymm2, ymmword ptr [rcx + rax - 0x60]
      46:      	vmovaps	ymm3, ymmword ptr [rcx + rax - 0x40]
      4c:      	vmovaps	ymm4, ymmword ptr [rcx + rax - 0x20]
      52:      	vmovaps	ymm5, ymmword ptr [rcx + rax]
      57:      	vmulps	ymm6, ymm5, ymm5
      5b:      	vmulps	ymm7, ymm4, ymm4
      5f:      	vmulps	ymm8, ymm3, ymm3
      63:      	vmulps	ymm9, ymm2, ymm2
      67:      	vaddps	ymm8, ymm9, ymm8
      6c:      	vaddps	ymm7, ymm8, ymm7
      70:      	vaddps	ymm6, ymm7, ymm6
      74:      	vsqrtps	ymm6, ymm6
      78:      	vaddps	ymm6, ymm6, ymm0
      7c:      	vdivps	ymm6, ymm1, ymm6
      80:      	vmulps	ymm2, ymm2, ymm6
      84:      	vmulps	ymm3, ymm3, ymm6
      88:      	vmulps	ymm4, ymm4, ymm6
      8c:      	vmulps	ymm5, ymm5, ymm6
      90:      	vmovaps	ymmword ptr [rdx + rax - 0x60], ymm2
      96:      	vmovaps	ymmword ptr [rdx + rax - 0x40], ymm3
      9c:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm4
      a2:      	vmovaps	ymmword ptr [rdx + rax], ymm5
      a7:      	sub	rax, -0x80
      ab:      	dec	r8
      ae:      	jne	0x40 <dex_normalize_Quatf8_independent+0x40>
      b0:      	vmovaps	xmm6, xmmword ptr [rsp]
      b5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      bb:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      c1:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      c7:      	add	rsp, 0x48
      cb:      	vzeroupper
      ce:      	ret

0000000000000000 <mag_normalize_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x203 <mag_normalize_Quatf8_independent+0x203>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <mag_normalize_Quatf8_independent+0x33>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x7
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x204 <mag_normalize_Quatf8_independent+0x204>
      33:      	xor	eax, eax
      35:      	sub	r8, rax
      38:      	shl	rax, 0x7
      3c:      	or	rax, 0x70
      40:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x70]
      46:      	vmulps	xmm1, xmm0, xmm0
      4a:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      4f:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      54:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      58:      	vaddss	xmm1, xmm1, xmm4
      5c:      	vaddss	xmm1, xmm1, xmm3
      60:      	vaddss	xmm1, xmm1, xmm2
      64:      	vsqrtss	xmm1, xmm1, xmm1
      68:      	vbroadcastss	xmm1, xmm1
      6d:      	vdivps	xmm0, xmm0, xmm1
      71:      	vmovups	xmmword ptr [rdx + rax - 0x70], xmm0
      77:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x60]
      7d:      	vmulps	xmm1, xmm0, xmm0
      81:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      86:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      8b:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      8f:      	vaddss	xmm1, xmm1, xmm4
      93:      	vaddss	xmm1, xmm1, xmm3
      97:      	vaddss	xmm1, xmm1, xmm2
      9b:      	vsqrtss	xmm1, xmm1, xmm1
      9f:      	vbroadcastss	xmm1, xmm1
      a4:      	vdivps	xmm0, xmm0, xmm1
      a8:      	vmovups	xmmword ptr [rdx + rax - 0x60], xmm0
      ae:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x50]
      b4:      	vmulps	xmm1, xmm0, xmm0
      b8:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      bd:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      c2:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      c6:      	vaddss	xmm1, xmm1, xmm4
      ca:      	vaddss	xmm1, xmm1, xmm3
      ce:      	vaddss	xmm1, xmm1, xmm2
      d2:      	vsqrtss	xmm1, xmm1, xmm1
      d6:      	vbroadcastss	xmm1, xmm1
      db:      	vdivps	xmm0, xmm0, xmm1
      df:      	vmovups	xmmword ptr [rdx + rax - 0x50], xmm0
      e5:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x40]
      eb:      	vmulps	xmm1, xmm0, xmm0
      ef:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      f4:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      f9:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      fd:      	vaddss	xmm1, xmm1, xmm4
     101:      	vaddss	xmm1, xmm1, xmm3
     105:      	vaddss	xmm1, xmm1, xmm2
     109:      	vsqrtss	xmm1, xmm1, xmm1
     10d:      	vbroadcastss	xmm1, xmm1
     112:      	vdivps	xmm0, xmm0, xmm1
     116:      	vmovups	xmmword ptr [rdx + rax - 0x40], xmm0
     11c:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x30]
     122:      	vmulps	xmm1, xmm0, xmm0
     126:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     12b:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     130:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     134:      	vaddss	xmm1, xmm1, xmm4
     138:      	vaddss	xmm1, xmm1, xmm3
     13c:      	vaddss	xmm1, xmm1, xmm2
     140:      	vsqrtss	xmm1, xmm1, xmm1
     144:      	vbroadcastss	xmm1, xmm1
     149:      	vdivps	xmm0, xmm0, xmm1
     14d:      	vmovups	xmmword ptr [rdx + rax - 0x30], xmm0
     153:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x20]
     159:      	vmulps	xmm1, xmm0, xmm0
     15d:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     162:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     167:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     16b:      	vaddss	xmm1, xmm1, xmm4
     16f:      	vaddss	xmm1, xmm1, xmm3
     173:      	vaddss	xmm1, xmm1, xmm2
     177:      	vsqrtss	xmm1, xmm1, xmm1
     17b:      	vbroadcastss	xmm1, xmm1
     180:      	vdivps	xmm0, xmm0, xmm1
     184:      	vmovups	xmmword ptr [rdx + rax - 0x20], xmm0
     18a:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x10]
     190:      	vmulps	xmm1, xmm0, xmm0
     194:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     199:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     19e:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     1a2:      	vaddss	xmm1, xmm1, xmm4
     1a6:      	vaddss	xmm1, xmm1, xmm3
     1aa:      	vaddss	xmm1, xmm1, xmm2
     1ae:      	vsqrtss	xmm1, xmm1, xmm1
     1b2:      	vbroadcastss	xmm1, xmm1
     1b7:      	vdivps	xmm0, xmm0, xmm1
     1bb:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm0
     1c1:      	vmovups	xmm0, xmmword ptr [rcx + rax]
     1c6:      	vmulps	xmm1, xmm0, xmm0
     1ca:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     1cf:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     1d4:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     1d8:      	vaddss	xmm1, xmm1, xmm4
     1dc:      	vaddss	xmm1, xmm1, xmm3
     1e0:      	vaddss	xmm1, xmm1, xmm2
     1e4:      	vsqrtss	xmm1, xmm1, xmm1
     1e8:      	vbroadcastss	xmm1, xmm1
     1ed:      	vdivps	xmm0, xmm0, xmm1
     1f1:      	vmovups	xmmword ptr [rdx + rax], xmm0
     1f6:      	sub	rax, -0x80
     1fa:      	dec	r8
     1fd:      	jne	0x40 <mag_normalize_Quatf8_independent+0x40>
     203:      	ret
     204:      	mov	rax, r8
     207:      	and	rax, -0x4
     20b:      	lea	r9, [rcx + 0x1fc]
     212:      	xor	r10d, r10d
     215:      	mov	r11, rax
     218:      	nop	dword ptr [rax + rax]
     220:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1fc]
     22a:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1f8]
     234:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1f4]
     23e:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1f0]
     248:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x17c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     253:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xfc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     25e:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x7c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     266:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x178], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     271:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xf8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     27c:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x78], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     284:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x174], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     28f:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xf4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     29a:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x74], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     2a2:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x170], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     2ad:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xf0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     2b8:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x70], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     2c0:      	vmulps	xmm4, xmm0, xmm0
     2c4:      	vmulps	xmm5, xmm1, xmm1
     2c8:      	vaddps	xmm4, xmm4, xmm5
     2cc:      	vmulps	xmm5, xmm2, xmm2
     2d0:      	vaddps	xmm4, xmm4, xmm5
     2d4:      	vmulps	xmm5, xmm3, xmm3
     2d8:      	vaddps	xmm4, xmm4, xmm5
     2dc:      	vsqrtps	xmm4, xmm4
     2e0:      	vdivps	xmm0, xmm0, xmm4
     2e4:      	vdivps	xmm1, xmm1, xmm4
     2e8:      	vdivps	xmm2, xmm2, xmm4
     2ec:      	vdivps	xmm3, xmm3, xmm4
     2f0:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     2f4:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     2f8:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     2fd:      	vmovups	xmmword ptr [rdx + r10], xmm4
     303:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     309:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     30e:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     314:      	vmovups	xmmword ptr [rdx + r10 + 0x80], xmm4
     31e:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     322:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     328:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     32e:      	vmovups	xmmword ptr [rdx + r10 + 0x100], xmm4
     338:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     33d:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     342:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     348:      	vmovups	xmmword ptr [rdx + r10 + 0x180], xmm0
     352:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1ec]
     35c:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1e8]
     366:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1e4]
     370:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1e0]
     37a:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x16c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     385:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xec], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     390:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x6c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     398:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x168], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     3a3:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xe8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     3ae:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x68], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     3b6:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x164], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     3c1:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xe4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     3cc:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x64], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     3d4:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x160], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     3df:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xe0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     3ea:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x60], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     3f2:      	vmulps	xmm4, xmm0, xmm0
     3f6:      	vmulps	xmm5, xmm1, xmm1
     3fa:      	vaddps	xmm4, xmm4, xmm5
     3fe:      	vmulps	xmm5, xmm2, xmm2
     402:      	vaddps	xmm4, xmm4, xmm5
     406:      	vmulps	xmm5, xmm3, xmm3
     40a:      	vaddps	xmm4, xmm4, xmm5
     40e:      	vsqrtps	xmm4, xmm4
     412:      	vdivps	xmm0, xmm0, xmm4
     416:      	vdivps	xmm1, xmm1, xmm4
     41a:      	vdivps	xmm2, xmm2, xmm4
     41e:      	vdivps	xmm3, xmm3, xmm4
     422:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     426:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     42a:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     42f:      	vmovups	xmmword ptr [rdx + r10 + 0x10], xmm4
     436:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     43c:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     441:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     447:      	vmovups	xmmword ptr [rdx + r10 + 0x90], xmm4
     451:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     455:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     45b:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     461:      	vmovups	xmmword ptr [rdx + r10 + 0x110], xmm4
     46b:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     470:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     475:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     47b:      	vmovups	xmmword ptr [rdx + r10 + 0x190], xmm0
     485:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1dc]
     48f:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1d8]
     499:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1d4]
     4a3:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1d0]
     4ad:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x15c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     4b8:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xdc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     4c3:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x5c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     4cb:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x158], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     4d6:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xd8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     4e1:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x58], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     4e9:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x154], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     4f4:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xd4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     4ff:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x54], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     507:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x150], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     512:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xd0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     51d:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x50], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     525:      	vmulps	xmm4, xmm0, xmm0
     529:      	vmulps	xmm5, xmm1, xmm1
     52d:      	vaddps	xmm4, xmm4, xmm5
     531:      	vmulps	xmm5, xmm2, xmm2
     535:      	vaddps	xmm4, xmm4, xmm5
     539:      	vmulps	xmm5, xmm3, xmm3
     53d:      	vaddps	xmm4, xmm4, xmm5
     541:      	vsqrtps	xmm4, xmm4
     545:      	vdivps	xmm0, xmm0, xmm4
     549:      	vdivps	xmm1, xmm1, xmm4
     54d:      	vdivps	xmm2, xmm2, xmm4
     551:      	vdivps	xmm3, xmm3, xmm4
     555:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     559:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     55d:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     562:      	vmovups	xmmword ptr [rdx + r10 + 0x20], xmm4
     569:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     56f:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     574:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     57a:      	vmovups	xmmword ptr [rdx + r10 + 0xa0], xmm4
     584:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     588:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     58e:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     594:      	vmovups	xmmword ptr [rdx + r10 + 0x120], xmm4
     59e:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     5a3:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     5a8:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     5ae:      	vmovups	xmmword ptr [rdx + r10 + 0x1a0], xmm0
     5b8:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1cc]
     5c2:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1c8]
     5cc:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1c4]
     5d6:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1c0]
     5e0:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x14c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     5eb:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xcc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     5f6:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x4c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     5fe:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x148], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     609:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xc8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     614:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x48], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     61c:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x144], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     627:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xc4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     632:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x44], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     63a:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x140], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     645:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xc0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     650:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x40], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     658:      	vmulps	xmm4, xmm0, xmm0
     65c:      	vmulps	xmm5, xmm1, xmm1
     660:      	vaddps	xmm4, xmm4, xmm5
     664:      	vmulps	xmm5, xmm2, xmm2
     668:      	vaddps	xmm4, xmm4, xmm5
     66c:      	vmulps	xmm5, xmm3, xmm3
     670:      	vaddps	xmm4, xmm4, xmm5
     674:      	vsqrtps	xmm4, xmm4
     678:      	vdivps	xmm0, xmm0, xmm4
     67c:      	vdivps	xmm1, xmm1, xmm4
     680:      	vdivps	xmm2, xmm2, xmm4
     684:      	vdivps	xmm3, xmm3, xmm4
     688:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     68c:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     690:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     695:      	vmovups	xmmword ptr [rdx + r10 + 0x30], xmm4
     69c:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     6a2:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     6a7:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     6ad:      	vmovups	xmmword ptr [rdx + r10 + 0xb0], xmm4
     6b7:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     6bb:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     6c1:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     6c7:      	vmovups	xmmword ptr [rdx + r10 + 0x130], xmm4
     6d1:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     6d6:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     6db:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     6e1:      	vmovups	xmmword ptr [rdx + r10 + 0x1b0], xmm0
     6eb:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1bc]
     6f5:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1b8]
     6ff:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1b4]
     709:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1b0]
     713:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x13c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     71e:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xbc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     729:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x3c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     731:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x138], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     73c:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xb8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     747:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x38], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     74f:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x134], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     75a:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xb4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     765:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x34], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     76d:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x130], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     778:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xb0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     783:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x30], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     78b:      	vmulps	xmm4, xmm0, xmm0
     78f:      	vmulps	xmm5, xmm1, xmm1
     793:      	vaddps	xmm4, xmm4, xmm5
     797:      	vmulps	xmm5, xmm2, xmm2
     79b:      	vaddps	xmm4, xmm4, xmm5
     79f:      	vmulps	xmm5, xmm3, xmm3
     7a3:      	vaddps	xmm4, xmm4, xmm5
     7a7:      	vsqrtps	xmm4, xmm4
     7ab:      	vdivps	xmm0, xmm0, xmm4
     7af:      	vdivps	xmm1, xmm1, xmm4
     7b3:      	vdivps	xmm2, xmm2, xmm4
     7b7:      	vdivps	xmm3, xmm3, xmm4
     7bb:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     7bf:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     7c3:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     7c8:      	vmovups	xmmword ptr [rdx + r10 + 0x40], xmm4
     7cf:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     7d5:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     7da:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     7e0:      	vmovups	xmmword ptr [rdx + r10 + 0xc0], xmm4
     7ea:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     7ee:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     7f4:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     7fa:      	vmovups	xmmword ptr [rdx + r10 + 0x140], xmm4
     804:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     809:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     80e:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     814:      	vmovups	xmmword ptr [rdx + r10 + 0x1c0], xmm0
     81e:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1ac]
     828:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1a8]
     832:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1a4]
     83c:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1a0]
     846:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x12c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     851:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xac], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     85c:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x2c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     864:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x128], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     86f:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xa8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     87a:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x28], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     882:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x124], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     88d:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xa4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     898:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x24], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     8a0:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x120], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     8ab:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xa0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     8b6:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x20], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     8be:      	vmulps	xmm4, xmm0, xmm0
     8c2:      	vmulps	xmm5, xmm1, xmm1
     8c6:      	vaddps	xmm4, xmm4, xmm5
     8ca:      	vmulps	xmm5, xmm2, xmm2
     8ce:      	vaddps	xmm4, xmm4, xmm5
     8d2:      	vmulps	xmm5, xmm3, xmm3
     8d6:      	vaddps	xmm4, xmm4, xmm5
     8da:      	vsqrtps	xmm4, xmm4
     8de:      	vdivps	xmm0, xmm0, xmm4
     8e2:      	vdivps	xmm1, xmm1, xmm4
     8e6:      	vdivps	xmm2, xmm2, xmm4
     8ea:      	vdivps	xmm3, xmm3, xmm4
     8ee:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     8f2:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     8f6:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     8fb:      	vmovups	xmmword ptr [rdx + r10 + 0x50], xmm4
     902:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     908:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     90d:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     913:      	vmovups	xmmword ptr [rdx + r10 + 0xd0], xmm4
     91d:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     921:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     927:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     92d:      	vmovups	xmmword ptr [rdx + r10 + 0x150], xmm4
     937:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     93c:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     941:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     947:      	vmovups	xmmword ptr [rdx + r10 + 0x1d0], xmm0
     951:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x19c]
     95b:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x198]
     965:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x194]
     96f:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x190]
     979:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x11c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     984:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x9c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     98f:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x1c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     997:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x118], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     9a2:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x98], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     9ad:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x18], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     9b5:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x114], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     9c0:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x94], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     9cb:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x14], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     9d3:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x110], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     9de:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x90], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     9e9:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     9f1:      	vmulps	xmm4, xmm0, xmm0
     9f5:      	vmulps	xmm5, xmm1, xmm1
     9f9:      	vaddps	xmm4, xmm4, xmm5
     9fd:      	vmulps	xmm5, xmm2, xmm2
     a01:      	vaddps	xmm4, xmm4, xmm5
     a05:      	vmulps	xmm5, xmm3, xmm3
     a09:      	vaddps	xmm4, xmm4, xmm5
     a0d:      	vsqrtps	xmm4, xmm4
     a11:      	vdivps	xmm0, xmm0, xmm4
     a15:      	vdivps	xmm1, xmm1, xmm4
     a19:      	vdivps	xmm2, xmm2, xmm4
     a1d:      	vdivps	xmm3, xmm3, xmm4
     a21:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     a25:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     a29:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     a2e:      	vmovups	xmmword ptr [rdx + r10 + 0x60], xmm4
     a35:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     a3b:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     a40:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     a46:      	vmovups	xmmword ptr [rdx + r10 + 0xe0], xmm4
     a50:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     a54:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     a5a:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     a60:      	vmovups	xmmword ptr [rdx + r10 + 0x160], xmm4
     a6a:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     a6f:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     a74:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     a7a:      	vmovups	xmmword ptr [rdx + r10 + 0x1e0], xmm0
     a84:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x18c]
     a8e:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x188]
     a98:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x184]
     aa2:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x180]
     aac:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x10c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     ab7:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x8c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     ac2:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xc], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     aca:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x108], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     ad5:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x88], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     ae0:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x8], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     ae8:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x104], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     af3:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x84], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     afe:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x4], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     b06:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x100], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     b11:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x80], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     b19:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     b20:      	vmulps	xmm4, xmm0, xmm0
     b24:      	vmulps	xmm5, xmm1, xmm1
     b28:      	vaddps	xmm4, xmm4, xmm5
     b2c:      	vmulps	xmm5, xmm2, xmm2
     b30:      	vaddps	xmm4, xmm4, xmm5
     b34:      	vmulps	xmm5, xmm3, xmm3
     b38:      	vaddps	xmm4, xmm4, xmm5
     b3c:      	vsqrtps	xmm4, xmm4
     b40:      	vdivps	xmm0, xmm0, xmm4
     b44:      	vdivps	xmm1, xmm1, xmm4
     b48:      	vdivps	xmm2, xmm2, xmm4
     b4c:      	vdivps	xmm3, xmm3, xmm4
     b50:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     b54:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     b58:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     b5d:      	vmovups	xmmword ptr [rdx + r10 + 0x70], xmm4
     b64:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     b6a:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     b6f:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     b75:      	vmovups	xmmword ptr [rdx + r10 + 0xf0], xmm4
     b7f:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     b83:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     b89:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     b8f:      	vmovups	xmmword ptr [rdx + r10 + 0x170], xmm4
     b99:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     b9e:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     ba3:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     ba9:      	vmovups	xmmword ptr [rdx + r10 + 0x1f0], xmm0
     bb3:      	add	r10, 0x200
     bba:      	add	r11, -0x4
     bbe:      	jne	0x220 <mag_normalize_Quatf8_independent+0x220>
     bc4:      	cmp	r8, rax
     bc7:      	je	0x203 <mag_normalize_Quatf8_independent+0x203>
     bcd:      	jmp	0x35 <mag_normalize_Quatf8_independent+0x35>

0000000000000000 <dex_normalized_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x5d <dex_normalized_Quatf_independent+0x5d>
       5:      	xor	eax, eax
       7:      	vmovss	xmm0, dword ptr [rip]   # 0xf <dex_normalized_Quatf_independent+0xf>
		000000000000000b:  IMAGE_REL_AMD64_REL32	__real@34000000
       f:      	vmovss	xmm1, dword ptr [rip]   # 0x17 <dex_normalized_Quatf_independent+0x17>
		0000000000000013:  IMAGE_REL_AMD64_REL32	__real@3f800000
      17:      	nop	word ptr [rax + rax]
      20:      	vmovaps	xmm2, xmmword ptr [rcx + rax]
      25:      	vmulps	xmm3, xmm2, xmm2
      29:      	vshufpd	xmm4, xmm3, xmm3, 0x1   # xmm4 = xmm3[1,0]
      2e:      	vaddps	xmm3, xmm3, xmm4
      32:      	vmovshdup	xmm4, xmm3      # xmm4 = xmm3[1,1,3,3]
      36:      	vaddss	xmm3, xmm3, xmm4
      3a:      	vsqrtss	xmm3, xmm3, xmm3
      3e:      	vaddss	xmm3, xmm3, xmm0
      42:      	vdivss	xmm3, xmm1, xmm3
      46:      	vbroadcastss	xmm3, xmm3
      4b:      	vmulps	xmm2, xmm2, xmm3
      4f:      	vmovaps	xmmword ptr [rdx + rax], xmm2
      54:      	add	rax, 0x10
      58:      	dec	r8
      5b:      	jne	0x20 <dex_normalized_Quatf_independent+0x20>
      5d:      	ret

0000000000000000 <mag_normalized_Quatf_independent>:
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
      4b:      	je	0xbe <mag_normalized_Quatf_independent+0xbe>
      4d:      	cmp	r8, 0x8
      51:      	jb	0x77 <mag_normalized_Quatf_independent+0x77>
      53:      	mov	rax, r8
      56:      	shl	rax, 0x4
      5a:      	lea	r9, [rdx + rax]
      5e:      	add	rax, rcx
      61:      	cmp	rdx, rax
      64:      	setb	al
      67:      	cmp	rcx, r9
      6a:      	setb	r9b
      6e:      	test	al, r9b
      71:      	je	0x10a <mag_normalized_Quatf_independent+0x10a>
      77:      	xor	eax, eax
      79:      	sub	r8, rax
      7c:      	shl	rax, 0x4
      80:      	vmovups	xmm0, xmmword ptr [rcx + rax]
      85:      	vmulps	xmm1, xmm0, xmm0
      89:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      8e:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      93:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      97:      	vaddss	xmm1, xmm1, xmm4
      9b:      	vaddss	xmm1, xmm1, xmm3
      9f:      	vaddss	xmm1, xmm1, xmm2
      a3:      	vsqrtss	xmm1, xmm1, xmm1
      a7:      	vbroadcastss	xmm1, xmm1
      ac:      	vdivps	xmm0, xmm0, xmm1
      b0:      	vmovups	xmmword ptr [rdx + rax], xmm0
      b5:      	add	rax, 0x10
      b9:      	dec	r8
      bc:      	jne	0x80 <mag_normalized_Quatf_independent+0x80>
      be:      	vmovaps	xmm6, xmmword ptr [rsp]
      c3:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      c9:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      cf:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      d5:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      db:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      e1:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      e7:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
      ed:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
      f6:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
      ff:      	add	rsp, 0xa8
     106:      	vzeroupper
     109:      	ret
     10a:      	mov	rax, r8
     10d:      	and	rax, -0x8
     111:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x11a <mag_normalized_Quatf_independent+0x11a>
		0000000000000116:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     11a:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x123 <mag_normalized_Quatf_independent+0x123>
		000000000000011f:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     123:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x12c <mag_normalized_Quatf_independent+0x12c>
		0000000000000128:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     12c:      	xor	r9d, r9d
     12f:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x138 <mag_normalized_Quatf_independent+0x138>
		0000000000000134:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     138:      	mov	r10, rax
     13b:      	nop	dword ptr [rax + rax]
     140:      	vmovups	ymm4, ymmword ptr [rcx + r9]
     146:      	vmovups	ymm7, ymmword ptr [rcx + r9 + 0x20]
     14d:      	vmovups	ymm6, ymmword ptr [rcx + r9 + 0x40]
     154:      	vmovups	ymm8, ymmword ptr [rcx + r9 + 0x60]
     15b:      	vpermps	ymm5, ymm0, ymm8
     160:      	vpermps	ymm9, ymm0, ymm6
     165:      	vblendps	ymm5, ymm9, ymm5, 0xc0  # ymm5 = ymm9[0,1,2,3,4,5],ymm5[6,7]
     16b:      	vmovups	xmm9, xmmword ptr [rcx + r9]
     171:      	vmovups	xmm10, xmmword ptr [rcx + r9 + 0x10]
     178:      	vmovups	xmm11, xmmword ptr [rcx + r9 + 0x20]
     17f:      	vunpcklps	xmm12, xmm9, xmm10 # xmm12 = xmm9[0],xmm10[0],xmm9[1],xmm10[1]
     184:      	vpermps	ymm13, ymm0, ymm7
     189:      	vblendps	xmm12, xmm13, xmm12, 0x3 # xmm12 = xmm12[0,1],xmm13[2,3]
     18f:      	vblendps	ymm5, ymm12, ymm5, 0xf0 # ymm5 = ymm12[0,1,2,3],ymm5[4,5,6,7]
     195:      	vpermps	ymm12, ymm1, ymm8
     19a:      	vpermps	ymm13, ymm1, ymm6
     19f:      	vblendps	ymm12, ymm13, ymm12, 0xc0 # ymm12 = ymm13[0,1,2,3,4,5],ymm12[6,7]
     1a5:      	vmovups	xmm13, xmmword ptr [rcx + r9 + 0x30]
     1ac:      	vunpcklps	xmm14, xmm11, xmm13 # xmm14 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     1b1:      	vpermps	ymm15, ymm1, ymm4
     1b6:      	vblendps	xmm14, xmm14, xmm15, 0x3 # xmm14 = xmm15[0,1],xmm14[2,3]
     1bc:      	vblendps	ymm12, ymm14, ymm12, 0xf0 # ymm12 = ymm14[0,1,2,3],ymm12[4,5,6,7]
     1c2:      	vpermps	ymm14, ymm2, ymm8
     1c7:      	vpermps	ymm15, ymm2, ymm6
     1cc:      	vblendps	ymm14, ymm15, ymm14, 0xc0 # ymm14 = ymm15[0,1,2,3,4,5],ymm14[6,7]
     1d2:      	vunpckhps	xmm9, xmm9, xmm10 # xmm9 = xmm9[2],xmm10[2],xmm9[3],xmm10[3]
     1d7:      	vpermps	ymm7, ymm2, ymm7
     1dc:      	vblendps	xmm7, xmm7, xmm9, 0x3   # xmm7 = xmm9[0,1],xmm7[2,3]
     1e2:      	vblendps	ymm7, ymm7, ymm14, 0xf0 # ymm7 = ymm7[0,1,2,3],ymm14[4,5,6,7]
     1e8:      	vpermps	ymm8, ymm3, ymm8
     1ed:      	vpermps	ymm6, ymm3, ymm6
     1f2:      	vblendps	ymm6, ymm6, ymm8, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm8[6,7]
     1f8:      	vunpckhps	xmm8, xmm11, xmm13 # xmm8 = xmm11[2],xmm13[2],xmm11[3],xmm13[3]
     1fd:      	vpermps	ymm4, ymm3, ymm4
     202:      	vblendps	xmm4, xmm8, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm8[2,3]
     208:      	vblendps	ymm4, ymm4, ymm6, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm6[4,5,6,7]
     20e:      	vmulps	ymm6, ymm5, ymm5
     212:      	vmulps	ymm8, ymm12, ymm12
     217:      	vaddps	ymm6, ymm8, ymm6
     21b:      	vmulps	ymm8, ymm7, ymm7
     21f:      	vaddps	ymm6, ymm8, ymm6
     223:      	vmulps	ymm8, ymm4, ymm4
     227:      	vaddps	ymm6, ymm8, ymm6
     22b:      	vsqrtps	ymm6, ymm6
     22f:      	vdivps	ymm5, ymm5, ymm6
     233:      	vdivps	ymm8, ymm12, ymm6
     237:      	vdivps	ymm7, ymm7, ymm6
     23b:      	vdivps	ymm4, ymm4, ymm6
     23f:      	vunpcklps	xmm6, xmm7, xmm4 # xmm6 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     243:      	vpermpd	ymm6, ymm6, 0x60        # ymm6 = ymm6[0,0,2,1]
     249:      	vunpcklps	xmm9, xmm5, xmm8 # xmm9 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
     24e:      	vpermpd	ymm9, ymm9, 0xd4        # ymm9 = ymm9[0,1,1,3]
     254:      	vblendps	ymm6, ymm9, ymm6, 0xcc  # ymm6 = ymm9[0,1],ymm6[2,3],ymm9[4,5],ymm6[6,7]
     25a:      	vunpckhps	xmm9, xmm7, xmm4 # xmm9 = xmm7[2],xmm4[2],xmm7[3],xmm4[3]
     25e:      	vpermpd	ymm9, ymm9, 0x60        # ymm9 = ymm9[0,0,2,1]
     264:      	vunpckhps	xmm10, xmm5, xmm8 # xmm10 = xmm5[2],xmm8[2],xmm5[3],xmm8[3]
     269:      	vpermpd	ymm10, ymm10, 0xd4      # ymm10 = ymm10[0,1,1,3]
     26f:      	vblendps	ymm9, ymm10, ymm9, 0xcc # ymm9 = ymm10[0,1],ymm9[2,3],ymm10[4,5],ymm9[6,7]
     275:      	vunpckhps	ymm10, ymm7, ymm4 # ymm10 = ymm7[2],ymm4[2],ymm7[3],ymm4[3],ymm7[6],ymm4[6],ymm7[7],ymm4[7]
     279:      	vpermpd	ymm10, ymm10, 0xe8      # ymm10 = ymm10[0,2,2,3]
     27f:      	vunpckhps	ymm11, ymm5, ymm8 # ymm11 = ymm5[2],ymm8[2],ymm5[3],ymm8[3],ymm5[6],ymm8[6],ymm5[7],ymm8[7]
     284:      	vpermpd	ymm11, ymm11, 0xf6      # ymm11 = ymm11[2,1,3,3]
     28a:      	vblendps	ymm10, ymm11, ymm10, 0xcc # ymm10 = ymm11[0,1],ymm10[2,3],ymm11[4,5],ymm10[6,7]
     290:      	vunpcklps	ymm4, ymm7, ymm4 # ymm4 = ymm7[0],ymm4[0],ymm7[1],ymm4[1],ymm7[4],ymm4[4],ymm7[5],ymm4[5]
     294:      	vpermpd	ymm4, ymm4, 0xe8        # ymm4 = ymm4[0,2,2,3]
     29a:      	vunpcklps	ymm5, ymm5, ymm8 # ymm5 = ymm5[0],ymm8[0],ymm5[1],ymm8[1],ymm5[4],ymm8[4],ymm5[5],ymm8[5]
     29f:      	vpermpd	ymm5, ymm5, 0xf6        # ymm5 = ymm5[2,1,3,3]
     2a5:      	vblendps	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
     2ab:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm4
     2b2:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm10
     2b9:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm9
     2c0:      	vmovups	ymmword ptr [rdx + r9], ymm6
     2c6:      	sub	r9, -0x80
     2ca:      	add	r10, -0x8
     2ce:      	jne	0x140 <mag_normalized_Quatf_independent+0x140>
     2d4:      	cmp	r8, rax
     2d7:      	je	0xbe <mag_normalized_Quatf_independent+0xbe>
     2dd:      	jmp	0x79 <mag_normalized_Quatf_independent+0x79>

0000000000000000 <dex_normalized_Quatf_dependent>:
       0:      	test	r8, r8
       3:      	je	0x7c <dex_normalized_Quatf_dependent+0x7c>
       5:      	add	rcx, 0x8
       9:      	vmovss	xmm3, dword ptr [rip]   # 0x11 <dex_normalized_Quatf_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <dex_normalized_Quatf_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3c800000
      19:      	vmovss	xmm1, dword ptr [rip]   # 0x21 <dex_normalized_Quatf_dependent+0x21>
		000000000000001d:  IMAGE_REL_AMD64_REL32	__real@34000000
      21:      	vmovss	xmm2, dword ptr [rip]   # 0x29 <dex_normalized_Quatf_dependent+0x29>
		0000000000000025:  IMAGE_REL_AMD64_REL32	__real@3f800000
      29:      	nop	dword ptr [rax]
      30:      	vmulss	xmm3, xmm3, xmm0
      34:      	vaddss	xmm3, xmm3, dword ptr [rcx - 0x8]
      39:      	vinsertps	xmm3, xmm3, dword ptr [rcx - 0x4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
      40:      	vmovhps	xmm3, xmm3, qword ptr [rcx] # xmm3 = xmm3[0,1],mem[0,1]
      44:      	vmulps	xmm4, xmm3, xmm3
      48:      	vshufpd	xmm5, xmm4, xmm4, 0x1   # xmm5 = xmm4[1,0]
      4d:      	vaddps	xmm4, xmm4, xmm5
      51:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
      55:      	vaddss	xmm4, xmm4, xmm5
      59:      	vsqrtss	xmm4, xmm4, xmm4
      5d:      	vaddss	xmm4, xmm4, xmm1
      61:      	vdivss	xmm4, xmm2, xmm4
      65:      	vbroadcastss	xmm4, xmm4
      6a:      	vmulps	xmm3, xmm3, xmm4
      6e:      	add	rcx, 0x10
      72:      	dec	r8
      75:      	jne	0x30 <dex_normalized_Quatf_dependent+0x30>
      77:      	vmovaps	xmmword ptr [rdx], xmm3
      7b:      	ret
      7c:      	vmovaps	xmm3, xmmword ptr [rip] # 0x84 <dex_normalized_Quatf_dependent+0x84>
		0000000000000080:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      84:      	vmovaps	xmmword ptr [rdx], xmm3
      88:      	ret

0000000000000000 <mag_normalized_Quatf_dependent>:
       0:      	test	r8, r8
       3:      	je	0x7b <mag_normalized_Quatf_dependent+0x7b>
       5:      	add	rcx, 0x8
       9:      	vmovss	xmm1, dword ptr [rip]   # 0x11 <mag_normalized_Quatf_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <mag_normalized_Quatf_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3c800000
      19:      	nop	dword ptr [rax]
      20:      	vmovss	xmm2, dword ptr [rcx - 0x4]
      25:      	vmulss	xmm1, xmm1, xmm0
      29:      	vaddss	xmm1, xmm1, dword ptr [rcx - 0x8]
      2e:      	vmovsd	xmm3, qword ptr [rcx]
      32:      	vmulss	xmm4, xmm1, xmm1
      36:      	vmulss	xmm5, xmm2, xmm2
      3a:      	vaddss	xmm4, xmm4, xmm5
      3e:      	vmulps	xmm5, xmm3, xmm3
      42:      	vaddss	xmm4, xmm4, xmm5
      46:      	vmovshdup	xmm5, xmm5      # xmm5 = xmm5[1,1,3,3]
      4a:      	vaddss	xmm4, xmm4, xmm5
      4e:      	vsqrtss	xmm4, xmm4, xmm4
      52:      	vdivss	xmm1, xmm1, xmm4
      56:      	add	rcx, 0x10
      5a:      	dec	r8
      5d:      	jne	0x20 <mag_normalized_Quatf_dependent+0x20>
      5f:      	vdivss	xmm0, xmm2, xmm4
      63:      	vbroadcastss	xmm2, xmm4
      68:      	vdivps	xmm2, xmm3, xmm2
      6c:      	vinsertps	xmm0, xmm1, xmm0, 0x10 # xmm0 = xmm1[0],xmm0[0],xmm1[2,3]
      72:      	vmovlhps	xmm0, xmm0, xmm2        # xmm0 = xmm0[0],xmm2[0]
      76:      	vmovups	xmmword ptr [rdx], xmm0
      7a:      	ret
      7b:      	vmovaps	xmm0, xmmword ptr [rip] # 0x83 <mag_normalized_Quatf_dependent+0x83>
		000000000000007f:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      83:      	vmovups	xmmword ptr [rdx], xmm0
      87:      	ret

0000000000000000 <dex_normalized_Quatd4_independent>:
       0:      	sub	rsp, 0x48
       4:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
       a:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      10:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      16:      	vmovapd	xmmword ptr [rsp], xmm6
      1b:      	test	r8, r8
      1e:      	je	0xb0 <dex_normalized_Quatd4_independent+0xb0>
      24:      	mov	eax, 0x60
      29:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x32 <dex_normalized_Quatd4_independent+0x32>
		000000000000002e:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      32:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x3b <dex_normalized_Quatd4_independent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovapd	ymm2, ymmword ptr [rcx + rax - 0x60]
      46:      	vmovapd	ymm3, ymmword ptr [rcx + rax - 0x40]
      4c:      	vmovapd	ymm4, ymmword ptr [rcx + rax - 0x20]
      52:      	vmovapd	ymm5, ymmword ptr [rcx + rax]
      57:      	vmulpd	ymm6, ymm5, ymm5
      5b:      	vmulpd	ymm7, ymm4, ymm4
      5f:      	vmulpd	ymm8, ymm3, ymm3
      63:      	vmulpd	ymm9, ymm2, ymm2
      67:      	vaddpd	ymm8, ymm9, ymm8
      6c:      	vaddpd	ymm7, ymm8, ymm7
      70:      	vaddpd	ymm6, ymm7, ymm6
      74:      	vsqrtpd	ymm6, ymm6
      78:      	vaddpd	ymm6, ymm6, ymm0
      7c:      	vdivpd	ymm6, ymm1, ymm6
      80:      	vmulpd	ymm2, ymm2, ymm6
      84:      	vmulpd	ymm3, ymm3, ymm6
      88:      	vmulpd	ymm4, ymm4, ymm6
      8c:      	vmulpd	ymm5, ymm5, ymm6
      90:      	vmovapd	ymmword ptr [rdx + rax - 0x60], ymm2
      96:      	vmovapd	ymmword ptr [rdx + rax - 0x40], ymm3
      9c:      	vmovapd	ymmword ptr [rdx + rax - 0x20], ymm4
      a2:      	vmovapd	ymmword ptr [rdx + rax], ymm5
      a7:      	sub	rax, -0x80
      ab:      	dec	r8
      ae:      	jne	0x40 <dex_normalized_Quatd4_independent+0x40>
      b0:      	vmovaps	xmm6, xmmword ptr [rsp]
      b5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      bb:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      c1:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      c7:      	add	rsp, 0x48
      cb:      	vzeroupper
      ce:      	ret

0000000000000000 <mag_normalized_Quatd4_independent>:
       0:      	sub	rsp, 0x28
       4:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	vmovapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0x13f <mag_normalized_Quatd4_independent+0x13f>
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
      3c:      	je	0x152 <mag_normalized_Quatd4_independent+0x152>
      42:      	xor	eax, eax
      44:      	sub	r8, rax
      47:      	shl	rax, 0x7
      4b:      	or	rax, 0x60
      4f:      	nop
      50:      	vmovupd	ymm0, ymmword ptr [rcx + rax - 0x60]
      56:      	vmulpd	ymm1, ymm0, ymm0
      5a:      	vextractf128	xmm2, ymm1, 0x1
      60:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      65:      	vaddsd	xmm1, xmm1, xmm3
      69:      	vaddsd	xmm1, xmm1, xmm2
      6d:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      72:      	vaddsd	xmm1, xmm1, xmm2
      76:      	vsqrtsd	xmm1, xmm1, xmm1
      7a:      	vbroadcastsd	ymm1, xmm1
      7f:      	vdivpd	ymm0, ymm0, ymm1
      83:      	vmovupd	ymmword ptr [rdx + rax - 0x60], ymm0
      89:      	vmovupd	ymm0, ymmword ptr [rcx + rax - 0x40]
      8f:      	vmulpd	ymm1, ymm0, ymm0
      93:      	vextractf128	xmm2, ymm1, 0x1
      99:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      9e:      	vaddsd	xmm1, xmm1, xmm3
      a2:      	vaddsd	xmm1, xmm1, xmm2
      a6:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      ab:      	vaddsd	xmm1, xmm1, xmm2
      af:      	vsqrtsd	xmm1, xmm1, xmm1
      b3:      	vbroadcastsd	ymm1, xmm1
      b8:      	vdivpd	ymm0, ymm0, ymm1
      bc:      	vmovupd	ymmword ptr [rdx + rax - 0x40], ymm0
      c2:      	vmovupd	ymm0, ymmword ptr [rcx + rax - 0x20]
      c8:      	vmulpd	ymm1, ymm0, ymm0
      cc:      	vextractf128	xmm2, ymm1, 0x1
      d2:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      d7:      	vaddsd	xmm1, xmm1, xmm3
      db:      	vaddsd	xmm1, xmm1, xmm2
      df:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      e4:      	vaddsd	xmm1, xmm1, xmm2
      e8:      	vsqrtsd	xmm1, xmm1, xmm1
      ec:      	vbroadcastsd	ymm1, xmm1
      f1:      	vdivpd	ymm0, ymm0, ymm1
      f5:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm0
      fb:      	vmovupd	ymm0, ymmword ptr [rcx + rax]
     100:      	vmulpd	ymm1, ymm0, ymm0
     104:      	vextractf128	xmm2, ymm1, 0x1
     10a:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     10f:      	vaddsd	xmm1, xmm1, xmm3
     113:      	vaddsd	xmm1, xmm1, xmm2
     117:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
     11c:      	vaddsd	xmm1, xmm1, xmm2
     120:      	vsqrtsd	xmm1, xmm1, xmm1
     124:      	vbroadcastsd	ymm1, xmm1
     129:      	vdivpd	ymm0, ymm0, ymm1
     12d:      	vmovupd	ymmword ptr [rdx + rax], ymm0
     132:      	sub	rax, -0x80
     136:      	dec	r8
     139:      	jne	0x50 <mag_normalized_Quatd4_independent+0x50>
     13f:      	vmovaps	xmm6, xmmword ptr [rsp]
     144:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     14a:      	add	rsp, 0x28
     14e:      	vzeroupper
     151:      	ret
     152:      	mov	rax, r8
     155:      	and	rax, -0x2
     159:      	xor	r9d, r9d
     15c:      	mov	r10, rax
     15f:      	nop
     160:      	vmovsd	xmm0, qword ptr [rcx + r9]
     166:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x8]
     16d:      	vmovsd	xmm2, qword ptr [rcx + r9 + 0x10]
     174:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x18]
     17b:      	vmovhpd	xmm0, xmm0, qword ptr [rcx + r9 + 0x80] # xmm0 = xmm0[0],mem[0]
     185:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + r9 + 0x88] # xmm1 = xmm1[0],mem[0]
     18f:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + r9 + 0x90] # xmm2 = xmm2[0],mem[0]
     199:      	vmulpd	xmm4, xmm0, xmm0
     19d:      	vmulpd	xmm5, xmm1, xmm1
     1a1:      	vaddpd	xmm4, xmm4, xmm5
     1a5:      	vmulpd	xmm5, xmm2, xmm2
     1a9:      	vaddpd	xmm4, xmm4, xmm5
     1ad:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0x98] # xmm3 = xmm3[0],mem[0]
     1b7:      	vmulpd	xmm5, xmm3, xmm3
     1bb:      	vaddpd	xmm4, xmm4, xmm5
     1bf:      	vsqrtpd	xmm4, xmm4
     1c3:      	vdivpd	xmm0, xmm0, xmm4
     1c7:      	vdivpd	xmm1, xmm1, xmm4
     1cb:      	vdivpd	xmm5, xmm2, xmm4
     1cf:      	vdivpd	xmm2, xmm3, xmm4
     1d3:      	vinsertf128	ymm3, ymm1, xmm2, 0x1
     1d9:      	vinsertf128	ymm4, ymm0, xmm5, 0x1
     1df:      	vunpcklpd	ymm3, ymm4, ymm3 # ymm3 = ymm4[0],ymm3[0],ymm4[2],ymm3[2]
     1e3:      	vmovupd	ymmword ptr [rdx + r9], ymm3
     1e9:      	vunpckhpd	xmm1, xmm1, xmm5 # xmm1 = xmm1[1],xmm5[1]
     1ed:      	vmovupd	xmmword ptr [rdx + r9 + 0x88], xmm1
     1f7:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x20]
     1fe:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x28]
     205:      	vmovsd	xmm4, qword ptr [rcx + r9 + 0x30]
     20c:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x38]
     213:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + r9 + 0xa0] # xmm1 = xmm1[0],mem[0]
     21d:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0xa8] # xmm3 = xmm3[0],mem[0]
     227:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + r9 + 0xb0] # xmm4 = xmm4[0],mem[0]
     231:      	vmulpd	xmm6, xmm1, xmm1
     235:      	vmulpd	xmm7, xmm3, xmm3
     239:      	vaddpd	xmm6, xmm6, xmm7
     23d:      	vmulpd	xmm7, xmm4, xmm4
     241:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + r9 + 0xb8] # xmm5 = xmm5[0],mem[0]
     24b:      	vaddpd	xmm6, xmm6, xmm7
     24f:      	vmulpd	xmm7, xmm5, xmm5
     253:      	vaddpd	xmm6, xmm6, xmm7
     257:      	vsqrtpd	xmm6, xmm6
     25b:      	vdivpd	xmm7, xmm1, xmm6
     25f:      	vdivpd	xmm3, xmm3, xmm6
     263:      	vdivpd	xmm4, xmm4, xmm6
     267:      	vdivpd	xmm1, xmm5, xmm6
     26b:      	vinsertf128	ymm5, ymm3, xmm1, 0x1
     271:      	vinsertf128	ymm6, ymm7, xmm4, 0x1
     277:      	vunpcklpd	ymm5, ymm6, ymm5 # ymm5 = ymm6[0],ymm5[0],ymm6[2],ymm5[2]
     27b:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm5
     282:      	vunpckhpd	xmm2, xmm2, xmm7 # xmm2 = xmm2[1],xmm7[1]
     286:      	vmovupd	xmmword ptr [rdx + r9 + 0x98], xmm2
     290:      	vunpckhpd	xmm2, xmm3, xmm4 # xmm2 = xmm3[1],xmm4[1]
     294:      	vmovupd	xmmword ptr [rdx + r9 + 0xa8], xmm2
     29e:      	vmovsd	xmm2, qword ptr [rcx + r9 + 0x40]
     2a5:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x48]
     2ac:      	vmovsd	xmm4, qword ptr [rcx + r9 + 0x50]
     2b3:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x58]
     2ba:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + r9 + 0xc0] # xmm2 = xmm2[0],mem[0]
     2c4:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0xc8] # xmm3 = xmm3[0],mem[0]
     2ce:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + r9 + 0xd0] # xmm4 = xmm4[0],mem[0]
     2d8:      	vmulpd	xmm6, xmm2, xmm2
     2dc:      	vmulpd	xmm7, xmm3, xmm3
     2e0:      	vaddpd	xmm6, xmm6, xmm7
     2e4:      	vmulpd	xmm7, xmm4, xmm4
     2e8:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + r9 + 0xd8] # xmm5 = xmm5[0],mem[0]
     2f2:      	vaddpd	xmm6, xmm6, xmm7
     2f6:      	vmulpd	xmm7, xmm5, xmm5
     2fa:      	vaddpd	xmm6, xmm6, xmm7
     2fe:      	vsqrtpd	xmm6, xmm6
     302:      	vdivpd	xmm7, xmm2, xmm6
     306:      	vdivpd	xmm3, xmm3, xmm6
     30a:      	vdivpd	xmm4, xmm4, xmm6
     30e:      	vdivpd	xmm2, xmm5, xmm6
     312:      	vinsertf128	ymm5, ymm3, xmm2, 0x1
     318:      	vinsertf128	ymm6, ymm7, xmm4, 0x1
     31e:      	vunpcklpd	ymm5, ymm6, ymm5 # ymm5 = ymm6[0],ymm5[0],ymm6[2],ymm5[2]
     322:      	vmovupd	ymmword ptr [rdx + r9 + 0x40], ymm5
     329:      	vunpckhpd	xmm1, xmm1, xmm7 # xmm1 = xmm1[1],xmm7[1]
     32d:      	vmovupd	xmmword ptr [rdx + r9 + 0xb8], xmm1
     337:      	vunpckhpd	xmm1, xmm3, xmm4 # xmm1 = xmm3[1],xmm4[1]
     33b:      	vmovupd	xmmword ptr [rdx + r9 + 0xc8], xmm1
     345:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x60]
     34c:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x68]
     353:      	vmovsd	xmm4, qword ptr [rcx + r9 + 0x70]
     35a:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x78]
     361:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + r9 + 0xe0] # xmm1 = xmm1[0],mem[0]
     36b:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0xe8] # xmm3 = xmm3[0],mem[0]
     375:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + r9 + 0xf0] # xmm4 = xmm4[0],mem[0]
     37f:      	vmulpd	xmm6, xmm1, xmm1
     383:      	vmulpd	xmm7, xmm3, xmm3
     387:      	vaddpd	xmm6, xmm6, xmm7
     38b:      	vmulpd	xmm7, xmm4, xmm4
     38f:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + r9 + 0xf8] # xmm5 = xmm5[0],mem[0]
     399:      	vaddpd	xmm6, xmm6, xmm7
     39d:      	vmulpd	xmm7, xmm5, xmm5
     3a1:      	vaddpd	xmm6, xmm6, xmm7
     3a5:      	vsqrtpd	xmm6, xmm6
     3a9:      	vdivpd	xmm1, xmm1, xmm6
     3ad:      	vdivpd	xmm3, xmm3, xmm6
     3b1:      	vdivpd	xmm4, xmm4, xmm6
     3b5:      	vdivpd	xmm5, xmm5, xmm6
     3b9:      	vunpcklpd	xmm6, xmm1, xmm3 # xmm6 = xmm1[0],xmm3[0]
     3bd:      	vmovupd	xmmword ptr [rdx + r9 + 0x60], xmm6
     3c4:      	vunpckhpd	xmm1, xmm2, xmm1 # xmm1 = xmm2[1],xmm1[1]
     3c8:      	vmovupd	xmmword ptr [rdx + r9 + 0xd8], xmm1
     3d2:      	vmovlpd	qword ptr [rdx + r9 + 0x70], xmm4
     3d9:      	vunpckhpd	xmm1, xmm3, xmm4 # xmm1 = xmm3[1],xmm4[1]
     3dd:      	vmovupd	xmmword ptr [rdx + r9 + 0xe8], xmm1
     3e7:      	vblendpd	xmm0, xmm0, xmm5, 0x1   # xmm0 = xmm5[0],xmm0[1]
     3ed:      	vmovupd	xmmword ptr [rdx + r9 + 0x78], xmm0
     3f4:      	vmovhpd	qword ptr [rdx + r9 + 0xf8], xmm5
     3fe:      	add	r9, 0x100
     405:      	add	r10, -0x2
     409:      	jne	0x160 <mag_normalized_Quatd4_independent+0x160>
     40f:      	cmp	r8, rax
     412:      	je	0x13f <mag_normalized_Quatd4_independent+0x13f>
     418:      	jmp	0x44 <mag_normalized_Quatd4_independent+0x44>

0000000000000000 <dex_normalizedx_Quatf8_independent>:
       0:      	sub	rsp, 0x48
       4:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      16:      	vmovaps	xmmword ptr [rsp], xmm6
      1b:      	test	r8, r8
      1e:      	je	0xb3 <dex_normalizedx_Quatf8_independent+0xb3>
      24:      	mov	eax, 0x60
      29:      	vxorps	xmm0, xmm0, xmm0
      2d:      	vbroadcastss	ymm1, dword ptr [rip] # 0x36 <dex_normalizedx_Quatf8_independent+0x36>
		0000000000000032:  IMAGE_REL_AMD64_REL32	__real@34000000
      36:      	nop	word ptr cs:[rax + rax]
      40:      	vmovaps	ymm2, ymmword ptr [rcx + rax - 0x60]
      46:      	vmovaps	ymm3, ymmword ptr [rcx + rax - 0x40]
      4c:      	vmovaps	ymm4, ymmword ptr [rcx + rax - 0x20]
      52:      	vmovaps	ymm5, ymmword ptr [rcx + rax]
      57:      	vmulps	ymm6, ymm5, ymm5
      5b:      	vmulps	ymm7, ymm4, ymm4
      5f:      	vmulps	ymm8, ymm3, ymm3
      63:      	vmulps	ymm9, ymm2, ymm2
      67:      	vaddps	ymm8, ymm9, ymm8
      6c:      	vaddps	ymm7, ymm8, ymm7
      70:      	vaddps	ymm6, ymm7, ymm6
      74:      	vsqrtps	ymm7, ymm6
      78:      	vcmpeqps	ymm6, ymm6, ymm0
      7d:      	vblendvps	ymm6, ymm7, ymm1, ymm6
      83:      	vdivps	ymm2, ymm2, ymm6
      87:      	vdivps	ymm3, ymm3, ymm6
      8b:      	vdivps	ymm4, ymm4, ymm6
      8f:      	vdivps	ymm5, ymm5, ymm6
      93:      	vmovaps	ymmword ptr [rdx + rax - 0x60], ymm2
      99:      	vmovaps	ymmword ptr [rdx + rax - 0x40], ymm3
      9f:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm4
      a5:      	vmovaps	ymmword ptr [rdx + rax], ymm5
      aa:      	sub	rax, -0x80
      ae:      	dec	r8
      b1:      	jne	0x40 <dex_normalizedx_Quatf8_independent+0x40>
      b3:      	vmovaps	xmm6, xmmword ptr [rsp]
      b8:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      be:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      c4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      ca:      	add	rsp, 0x48
      ce:      	vzeroupper
      d1:      	ret

0000000000000000 <mag_normalizedx_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x203 <mag_normalizedx_Quatf8_independent+0x203>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <mag_normalizedx_Quatf8_independent+0x33>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x7
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x204 <mag_normalizedx_Quatf8_independent+0x204>
      33:      	xor	eax, eax
      35:      	sub	r8, rax
      38:      	shl	rax, 0x7
      3c:      	or	rax, 0x70
      40:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x70]
      46:      	vmulps	xmm1, xmm0, xmm0
      4a:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      4f:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      54:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      58:      	vaddss	xmm1, xmm1, xmm4
      5c:      	vaddss	xmm1, xmm1, xmm3
      60:      	vaddss	xmm1, xmm1, xmm2
      64:      	vsqrtss	xmm1, xmm1, xmm1
      68:      	vbroadcastss	xmm1, xmm1
      6d:      	vdivps	xmm0, xmm0, xmm1
      71:      	vmovups	xmmword ptr [rdx + rax - 0x70], xmm0
      77:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x60]
      7d:      	vmulps	xmm1, xmm0, xmm0
      81:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      86:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      8b:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      8f:      	vaddss	xmm1, xmm1, xmm4
      93:      	vaddss	xmm1, xmm1, xmm3
      97:      	vaddss	xmm1, xmm1, xmm2
      9b:      	vsqrtss	xmm1, xmm1, xmm1
      9f:      	vbroadcastss	xmm1, xmm1
      a4:      	vdivps	xmm0, xmm0, xmm1
      a8:      	vmovups	xmmword ptr [rdx + rax - 0x60], xmm0
      ae:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x50]
      b4:      	vmulps	xmm1, xmm0, xmm0
      b8:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      bd:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      c2:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      c6:      	vaddss	xmm1, xmm1, xmm4
      ca:      	vaddss	xmm1, xmm1, xmm3
      ce:      	vaddss	xmm1, xmm1, xmm2
      d2:      	vsqrtss	xmm1, xmm1, xmm1
      d6:      	vbroadcastss	xmm1, xmm1
      db:      	vdivps	xmm0, xmm0, xmm1
      df:      	vmovups	xmmword ptr [rdx + rax - 0x50], xmm0
      e5:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x40]
      eb:      	vmulps	xmm1, xmm0, xmm0
      ef:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      f4:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      f9:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      fd:      	vaddss	xmm1, xmm1, xmm4
     101:      	vaddss	xmm1, xmm1, xmm3
     105:      	vaddss	xmm1, xmm1, xmm2
     109:      	vsqrtss	xmm1, xmm1, xmm1
     10d:      	vbroadcastss	xmm1, xmm1
     112:      	vdivps	xmm0, xmm0, xmm1
     116:      	vmovups	xmmword ptr [rdx + rax - 0x40], xmm0
     11c:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x30]
     122:      	vmulps	xmm1, xmm0, xmm0
     126:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     12b:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     130:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     134:      	vaddss	xmm1, xmm1, xmm4
     138:      	vaddss	xmm1, xmm1, xmm3
     13c:      	vaddss	xmm1, xmm1, xmm2
     140:      	vsqrtss	xmm1, xmm1, xmm1
     144:      	vbroadcastss	xmm1, xmm1
     149:      	vdivps	xmm0, xmm0, xmm1
     14d:      	vmovups	xmmword ptr [rdx + rax - 0x30], xmm0
     153:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x20]
     159:      	vmulps	xmm1, xmm0, xmm0
     15d:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     162:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     167:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     16b:      	vaddss	xmm1, xmm1, xmm4
     16f:      	vaddss	xmm1, xmm1, xmm3
     173:      	vaddss	xmm1, xmm1, xmm2
     177:      	vsqrtss	xmm1, xmm1, xmm1
     17b:      	vbroadcastss	xmm1, xmm1
     180:      	vdivps	xmm0, xmm0, xmm1
     184:      	vmovups	xmmword ptr [rdx + rax - 0x20], xmm0
     18a:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x10]
     190:      	vmulps	xmm1, xmm0, xmm0
     194:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     199:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     19e:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     1a2:      	vaddss	xmm1, xmm1, xmm4
     1a6:      	vaddss	xmm1, xmm1, xmm3
     1aa:      	vaddss	xmm1, xmm1, xmm2
     1ae:      	vsqrtss	xmm1, xmm1, xmm1
     1b2:      	vbroadcastss	xmm1, xmm1
     1b7:      	vdivps	xmm0, xmm0, xmm1
     1bb:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm0
     1c1:      	vmovups	xmm0, xmmword ptr [rcx + rax]
     1c6:      	vmulps	xmm1, xmm0, xmm0
     1ca:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     1cf:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     1d4:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     1d8:      	vaddss	xmm1, xmm1, xmm4
     1dc:      	vaddss	xmm1, xmm1, xmm3
     1e0:      	vaddss	xmm1, xmm1, xmm2
     1e4:      	vsqrtss	xmm1, xmm1, xmm1
     1e8:      	vbroadcastss	xmm1, xmm1
     1ed:      	vdivps	xmm0, xmm0, xmm1
     1f1:      	vmovups	xmmword ptr [rdx + rax], xmm0
     1f6:      	sub	rax, -0x80
     1fa:      	dec	r8
     1fd:      	jne	0x40 <mag_normalizedx_Quatf8_independent+0x40>
     203:      	ret
     204:      	mov	rax, r8
     207:      	and	rax, -0x4
     20b:      	lea	r9, [rcx + 0x1fc]
     212:      	xor	r10d, r10d
     215:      	mov	r11, rax
     218:      	nop	dword ptr [rax + rax]
     220:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1fc]
     22a:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1f8]
     234:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1f4]
     23e:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1f0]
     248:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x17c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     253:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xfc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     25e:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x7c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     266:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x178], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     271:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xf8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     27c:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x78], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     284:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x174], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     28f:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xf4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     29a:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x74], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     2a2:      	vmulps	xmm4, xmm0, xmm0
     2a6:      	vmulps	xmm5, xmm1, xmm1
     2aa:      	vaddps	xmm4, xmm4, xmm5
     2ae:      	vmulps	xmm5, xmm2, xmm2
     2b2:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x170], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     2bd:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xf0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     2c8:      	vaddps	xmm4, xmm4, xmm5
     2cc:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x70], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     2d4:      	vmulps	xmm5, xmm3, xmm3
     2d8:      	vaddps	xmm4, xmm4, xmm5
     2dc:      	vsqrtps	xmm4, xmm4
     2e0:      	vdivps	xmm0, xmm0, xmm4
     2e4:      	vdivps	xmm1, xmm1, xmm4
     2e8:      	vdivps	xmm2, xmm2, xmm4
     2ec:      	vdivps	xmm3, xmm3, xmm4
     2f0:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     2f4:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     2f8:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     2fd:      	vmovups	xmmword ptr [rdx + r10], xmm4
     303:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     309:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     30e:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     314:      	vmovups	xmmword ptr [rdx + r10 + 0x80], xmm4
     31e:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     322:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     328:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     32e:      	vmovups	xmmword ptr [rdx + r10 + 0x100], xmm4
     338:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     33d:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     342:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     348:      	vmovups	xmmword ptr [rdx + r10 + 0x180], xmm0
     352:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1ec]
     35c:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1e8]
     366:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1e4]
     370:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1e0]
     37a:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x16c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     385:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xec], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     390:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x6c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     398:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x168], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     3a3:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xe8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     3ae:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x68], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     3b6:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x164], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     3c1:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xe4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     3cc:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x64], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     3d4:      	vmulps	xmm4, xmm0, xmm0
     3d8:      	vmulps	xmm5, xmm1, xmm1
     3dc:      	vaddps	xmm4, xmm4, xmm5
     3e0:      	vmulps	xmm5, xmm2, xmm2
     3e4:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x160], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     3ef:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xe0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     3fa:      	vaddps	xmm4, xmm4, xmm5
     3fe:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x60], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     406:      	vmulps	xmm5, xmm3, xmm3
     40a:      	vaddps	xmm4, xmm4, xmm5
     40e:      	vsqrtps	xmm4, xmm4
     412:      	vdivps	xmm0, xmm0, xmm4
     416:      	vdivps	xmm1, xmm1, xmm4
     41a:      	vdivps	xmm2, xmm2, xmm4
     41e:      	vdivps	xmm3, xmm3, xmm4
     422:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     426:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     42a:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     42f:      	vmovups	xmmword ptr [rdx + r10 + 0x10], xmm4
     436:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     43c:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     441:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     447:      	vmovups	xmmword ptr [rdx + r10 + 0x90], xmm4
     451:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     455:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     45b:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     461:      	vmovups	xmmword ptr [rdx + r10 + 0x110], xmm4
     46b:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     470:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     475:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     47b:      	vmovups	xmmword ptr [rdx + r10 + 0x190], xmm0
     485:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1dc]
     48f:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1d8]
     499:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1d4]
     4a3:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1d0]
     4ad:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x15c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     4b8:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xdc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     4c3:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x5c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     4cb:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x158], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     4d6:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xd8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     4e1:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x58], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     4e9:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x154], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     4f4:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xd4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     4ff:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x54], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     507:      	vmulps	xmm4, xmm0, xmm0
     50b:      	vmulps	xmm5, xmm1, xmm1
     50f:      	vaddps	xmm4, xmm4, xmm5
     513:      	vmulps	xmm5, xmm2, xmm2
     517:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x150], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     522:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xd0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     52d:      	vaddps	xmm4, xmm4, xmm5
     531:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x50], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     539:      	vmulps	xmm5, xmm3, xmm3
     53d:      	vaddps	xmm4, xmm4, xmm5
     541:      	vsqrtps	xmm4, xmm4
     545:      	vdivps	xmm0, xmm0, xmm4
     549:      	vdivps	xmm1, xmm1, xmm4
     54d:      	vdivps	xmm2, xmm2, xmm4
     551:      	vdivps	xmm3, xmm3, xmm4
     555:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     559:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     55d:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     562:      	vmovups	xmmword ptr [rdx + r10 + 0x20], xmm4
     569:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     56f:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     574:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     57a:      	vmovups	xmmword ptr [rdx + r10 + 0xa0], xmm4
     584:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     588:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     58e:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     594:      	vmovups	xmmword ptr [rdx + r10 + 0x120], xmm4
     59e:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     5a3:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     5a8:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     5ae:      	vmovups	xmmword ptr [rdx + r10 + 0x1a0], xmm0
     5b8:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1cc]
     5c2:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1c8]
     5cc:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1c4]
     5d6:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1c0]
     5e0:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x14c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     5eb:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xcc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     5f6:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x4c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     5fe:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x148], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     609:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xc8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     614:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x48], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     61c:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x144], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     627:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xc4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     632:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x44], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     63a:      	vmulps	xmm4, xmm0, xmm0
     63e:      	vmulps	xmm5, xmm1, xmm1
     642:      	vaddps	xmm4, xmm4, xmm5
     646:      	vmulps	xmm5, xmm2, xmm2
     64a:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x140], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     655:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xc0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     660:      	vaddps	xmm4, xmm4, xmm5
     664:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x40], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     66c:      	vmulps	xmm5, xmm3, xmm3
     670:      	vaddps	xmm4, xmm4, xmm5
     674:      	vsqrtps	xmm4, xmm4
     678:      	vdivps	xmm0, xmm0, xmm4
     67c:      	vdivps	xmm1, xmm1, xmm4
     680:      	vdivps	xmm2, xmm2, xmm4
     684:      	vdivps	xmm3, xmm3, xmm4
     688:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     68c:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     690:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     695:      	vmovups	xmmword ptr [rdx + r10 + 0x30], xmm4
     69c:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     6a2:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     6a7:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     6ad:      	vmovups	xmmword ptr [rdx + r10 + 0xb0], xmm4
     6b7:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     6bb:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     6c1:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     6c7:      	vmovups	xmmword ptr [rdx + r10 + 0x130], xmm4
     6d1:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     6d6:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     6db:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     6e1:      	vmovups	xmmword ptr [rdx + r10 + 0x1b0], xmm0
     6eb:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1bc]
     6f5:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1b8]
     6ff:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1b4]
     709:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1b0]
     713:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x13c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     71e:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xbc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     729:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x3c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     731:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x138], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     73c:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xb8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     747:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x38], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     74f:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x134], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     75a:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xb4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     765:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x34], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     76d:      	vmulps	xmm4, xmm0, xmm0
     771:      	vmulps	xmm5, xmm1, xmm1
     775:      	vaddps	xmm4, xmm4, xmm5
     779:      	vmulps	xmm5, xmm2, xmm2
     77d:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x130], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     788:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xb0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     793:      	vaddps	xmm4, xmm4, xmm5
     797:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x30], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     79f:      	vmulps	xmm5, xmm3, xmm3
     7a3:      	vaddps	xmm4, xmm4, xmm5
     7a7:      	vsqrtps	xmm4, xmm4
     7ab:      	vdivps	xmm0, xmm0, xmm4
     7af:      	vdivps	xmm1, xmm1, xmm4
     7b3:      	vdivps	xmm2, xmm2, xmm4
     7b7:      	vdivps	xmm3, xmm3, xmm4
     7bb:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     7bf:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     7c3:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     7c8:      	vmovups	xmmword ptr [rdx + r10 + 0x40], xmm4
     7cf:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     7d5:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     7da:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     7e0:      	vmovups	xmmword ptr [rdx + r10 + 0xc0], xmm4
     7ea:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     7ee:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     7f4:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     7fa:      	vmovups	xmmword ptr [rdx + r10 + 0x140], xmm4
     804:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     809:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     80e:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     814:      	vmovups	xmmword ptr [rdx + r10 + 0x1c0], xmm0
     81e:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1ac]
     828:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1a8]
     832:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1a4]
     83c:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1a0]
     846:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x12c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     851:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xac], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     85c:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x2c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     864:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x128], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     86f:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xa8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     87a:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x28], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     882:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x124], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     88d:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xa4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     898:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x24], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     8a0:      	vmulps	xmm4, xmm0, xmm0
     8a4:      	vmulps	xmm5, xmm1, xmm1
     8a8:      	vaddps	xmm4, xmm4, xmm5
     8ac:      	vmulps	xmm5, xmm2, xmm2
     8b0:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x120], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     8bb:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xa0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     8c6:      	vaddps	xmm4, xmm4, xmm5
     8ca:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x20], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     8d2:      	vmulps	xmm5, xmm3, xmm3
     8d6:      	vaddps	xmm4, xmm4, xmm5
     8da:      	vsqrtps	xmm4, xmm4
     8de:      	vdivps	xmm0, xmm0, xmm4
     8e2:      	vdivps	xmm1, xmm1, xmm4
     8e6:      	vdivps	xmm2, xmm2, xmm4
     8ea:      	vdivps	xmm3, xmm3, xmm4
     8ee:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     8f2:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     8f6:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     8fb:      	vmovups	xmmword ptr [rdx + r10 + 0x50], xmm4
     902:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     908:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     90d:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     913:      	vmovups	xmmword ptr [rdx + r10 + 0xd0], xmm4
     91d:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     921:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     927:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     92d:      	vmovups	xmmword ptr [rdx + r10 + 0x150], xmm4
     937:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     93c:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     941:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     947:      	vmovups	xmmword ptr [rdx + r10 + 0x1d0], xmm0
     951:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x19c]
     95b:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x198]
     965:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x194]
     96f:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x190]
     979:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x11c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     984:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x9c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     98f:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x1c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     997:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x118], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     9a2:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x98], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     9ad:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x18], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     9b5:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x114], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     9c0:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x94], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     9cb:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x14], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     9d3:      	vmulps	xmm4, xmm0, xmm0
     9d7:      	vmulps	xmm5, xmm1, xmm1
     9db:      	vaddps	xmm4, xmm4, xmm5
     9df:      	vmulps	xmm5, xmm2, xmm2
     9e3:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x110], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     9ee:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x90], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     9f9:      	vaddps	xmm4, xmm4, xmm5
     9fd:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     a05:      	vmulps	xmm5, xmm3, xmm3
     a09:      	vaddps	xmm4, xmm4, xmm5
     a0d:      	vsqrtps	xmm4, xmm4
     a11:      	vdivps	xmm0, xmm0, xmm4
     a15:      	vdivps	xmm1, xmm1, xmm4
     a19:      	vdivps	xmm2, xmm2, xmm4
     a1d:      	vdivps	xmm3, xmm3, xmm4
     a21:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     a25:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     a29:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     a2e:      	vmovups	xmmword ptr [rdx + r10 + 0x60], xmm4
     a35:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     a3b:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     a40:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     a46:      	vmovups	xmmword ptr [rdx + r10 + 0xe0], xmm4
     a50:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     a54:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     a5a:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     a60:      	vmovups	xmmword ptr [rdx + r10 + 0x160], xmm4
     a6a:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     a6f:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     a74:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     a7a:      	vmovups	xmmword ptr [rdx + r10 + 0x1e0], xmm0
     a84:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x18c]
     a8e:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x188]
     a98:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x184]
     aa2:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x180]
     aac:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x10c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     ab7:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x8c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     ac2:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xc], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     aca:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x108], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     ad5:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x88], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     ae0:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x8], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     ae8:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x104], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     af3:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x84], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     afe:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x4], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     b06:      	vmulps	xmm4, xmm0, xmm0
     b0a:      	vmulps	xmm5, xmm1, xmm1
     b0e:      	vaddps	xmm4, xmm4, xmm5
     b12:      	vmulps	xmm5, xmm2, xmm2
     b16:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x100], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     b21:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x80], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     b29:      	vaddps	xmm4, xmm4, xmm5
     b2d:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     b34:      	vmulps	xmm5, xmm3, xmm3
     b38:      	vaddps	xmm4, xmm4, xmm5
     b3c:      	vsqrtps	xmm4, xmm4
     b40:      	vdivps	xmm0, xmm0, xmm4
     b44:      	vdivps	xmm1, xmm1, xmm4
     b48:      	vdivps	xmm2, xmm2, xmm4
     b4c:      	vdivps	xmm3, xmm3, xmm4
     b50:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     b54:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     b58:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     b5d:      	vmovups	xmmword ptr [rdx + r10 + 0x70], xmm4
     b64:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     b6a:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     b6f:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     b75:      	vmovups	xmmword ptr [rdx + r10 + 0xf0], xmm4
     b7f:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     b83:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     b89:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     b8f:      	vmovups	xmmword ptr [rdx + r10 + 0x170], xmm4
     b99:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     b9e:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     ba3:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     ba9:      	vmovups	xmmword ptr [rdx + r10 + 0x1f0], xmm0
     bb3:      	add	r10, 0x200
     bba:      	add	r11, -0x4
     bbe:      	jne	0x220 <mag_normalizedx_Quatf8_independent+0x220>
     bc4:      	cmp	r8, rax
     bc7:      	je	0x203 <mag_normalizedx_Quatf8_independent+0x203>
     bcd:      	jmp	0x35 <mag_normalizedx_Quatf8_independent+0x35>

0000000000000000 <dex_hamilton_Quatf_dependent>:
       0:      	sub	rsp, 0x68
       4:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovaps	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0xfd <dex_hamilton_Quatf_dependent+0xfd>
      30:      	add	rcx, 0x1c
      34:      	vmovss	xmm0, dword ptr [rip]   # 0x3c <dex_hamilton_Quatf_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3e800000
      3c:      	vmovss	xmm9, dword ptr [rip]   # 0x44 <dex_hamilton_Quatf_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3c800000
      44:      	nop	word ptr cs:[rax + rax]
      50:      	vmovss	xmm3, dword ptr [rcx - 0x1c]
      55:      	vmovss	xmm2, dword ptr [rcx - 0x18]
      5a:      	vmovss	xmm1, dword ptr [rcx - 0x14]
      5f:      	vmovss	xmm6, dword ptr [rcx - 0x10]
      64:      	vmovss	xmm5, dword ptr [rcx - 0x8]
      69:      	vmovss	xmm4, dword ptr [rcx - 0x4]
      6e:      	vmovss	xmm7, dword ptr [rcx]
      72:      	vmulss	xmm0, xmm9, xmm0
      76:      	vaddss	xmm8, xmm0, dword ptr [rcx - 0xc]
      7b:      	vmulss	xmm0, xmm3, xmm7
      7f:      	vmulss	xmm10, xmm8, xmm6
      83:      	vaddss	xmm0, xmm10, xmm0
      87:      	vmulss	xmm10, xmm1, xmm5
      8b:      	vaddss	xmm0, xmm10, xmm0
      8f:      	vmulss	xmm10, xmm2, xmm4
      93:      	vsubss	xmm0, xmm0, xmm10
      98:      	add	rcx, 0x20
      9c:      	dec	r8
      9f:      	jne	0x50 <dex_hamilton_Quatf_dependent+0x50>
      a1:      	vmulss	xmm9, xmm2, xmm7
      a5:      	vmulss	xmm10, xmm8, xmm1
      a9:      	vsubss	xmm9, xmm9, xmm10
      ae:      	vmulss	xmm10, xmm6, xmm5
      b2:      	vaddss	xmm9, xmm10, xmm9
      b7:      	vmulss	xmm10, xmm3, xmm4
      bb:      	vaddss	xmm9, xmm10, xmm9
      c0:      	vmulss	xmm10, xmm1, xmm7
      c4:      	vmulss	xmm11, xmm8, xmm2
      c8:      	vaddss	xmm10, xmm11, xmm10
      cd:      	vmulss	xmm11, xmm3, xmm5
      d1:      	vsubss	xmm10, xmm10, xmm11
      d6:      	vmulss	xmm11, xmm6, xmm4
      da:      	vaddss	xmm10, xmm11, xmm10
      df:      	vmulss	xmm6, xmm6, xmm7
      e3:      	vmulss	xmm3, xmm8, xmm3
      e7:      	vsubss	xmm3, xmm6, xmm3
      eb:      	vmulss	xmm2, xmm2, xmm5
      ef:      	vsubss	xmm2, xmm3, xmm2
      f3:      	vmulss	xmm1, xmm1, xmm4
      f7:      	vsubss	xmm1, xmm2, xmm1
      fb:      	jmp	0x113 <dex_hamilton_Quatf_dependent+0x113>
      fd:      	vmovss	xmm1, dword ptr [rip]   # 0x105 <dex_hamilton_Quatf_dependent+0x105>
		0000000000000101:  IMAGE_REL_AMD64_REL32	__real@3f800000
     105:      	vxorps	xmm0, xmm0, xmm0
     109:      	vxorps	xmm9, xmm9, xmm9
     10e:      	vxorps	xmm10, xmm10, xmm10
     113:      	vmovss	dword ptr [rdx], xmm0
     117:      	vmovss	dword ptr [rdx + 0x4], xmm9
     11c:      	vmovss	dword ptr [rdx + 0x8], xmm10
     121:      	vmovss	dword ptr [rdx + 0xc], xmm1
     126:      	vmovaps	xmm6, xmmword ptr [rsp]
     12b:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     131:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     137:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     13d:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     143:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     149:      	add	rsp, 0x68
     14d:      	ret

0000000000000000 <mag_hamilton_Quatf_dependent>:
       0:      	sub	rsp, 0x78
       4:      	vmovaps	xmmword ptr [rsp + 0x60], xmm12
       a:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
      10:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      16:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      1c:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      22:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      28:      	vmovaps	xmmword ptr [rsp], xmm6
      2d:      	test	r8, r8
      30:      	je	0x118 <mag_hamilton_Quatf_dependent+0x118>
      36:      	add	rcx, 0x1c
      3a:      	vmovss	xmm0, dword ptr [rip]   # 0x42 <mag_hamilton_Quatf_dependent+0x42>
		000000000000003e:  IMAGE_REL_AMD64_REL32	__real@3e800000
      42:      	vmovss	xmm7, dword ptr [rip]   # 0x4a <mag_hamilton_Quatf_dependent+0x4a>
		0000000000000046:  IMAGE_REL_AMD64_REL32	__real@3c800000
      4a:      	nop	word ptr [rax + rax]
      50:      	vmovss	xmm1, dword ptr [rcx - 0x14]
      55:      	vmovss	xmm3, dword ptr [rcx - 0x10]
      5a:      	vmovsd	xmm4, qword ptr [rcx - 0x1c]
      5f:      	vmovsd	xmm2, qword ptr [rcx - 0x8]
      64:      	vmovss	xmm5, dword ptr [rcx]
      68:      	vmulss	xmm0, xmm0, xmm7
      6c:      	vaddss	xmm6, xmm0, dword ptr [rcx - 0xc]
      71:      	vmulss	xmm0, xmm4, xmm5
      75:      	vmulss	xmm8, xmm3, xmm6
      79:      	vaddss	xmm0, xmm8, xmm0
      7d:      	vblendps	xmm8, xmm4, xmm1, 0x1   # xmm8 = xmm1[0],xmm4[1,2,3]
      83:      	vmulps	xmm8, xmm8, xmm2
      87:      	vmovshdup	xmm9, xmm8      # xmm9 = xmm8[1,1,3,3]
      8c:      	vsubss	xmm8, xmm8, xmm9
      91:      	vaddss	xmm0, xmm8, xmm0
      95:      	add	rcx, 0x20
      99:      	dec	r8
      9c:      	jne	0x50 <mag_hamilton_Quatf_dependent+0x50>
      9e:      	vmovshdup	xmm8, xmm4      # xmm8 = xmm4[1,1,3,3]
      a2:      	vinsertps	xmm7, xmm8, xmm1, 0x10 # xmm7 = xmm8[0],xmm1[0],xmm8[2,3]
      a8:      	vbroadcastss	xmm9, xmm5
      ad:      	vmulps	xmm7, xmm9, xmm7
      b1:      	vbroadcastss	xmm9, xmm3
      b6:      	vmulps	xmm9, xmm9, xmm2
      ba:      	vaddps	xmm7, xmm9, xmm7
      be:      	vmovshdup	xmm9, xmm2      # xmm9 = xmm2[1,1,3,3]
      c2:      	vinsertps	xmm10, xmm9, xmm6, 0x10 # xmm10 = xmm9[0],xmm6[0],xmm9[2,3]
      c8:      	vmulps	xmm10, xmm10, xmm4
      cc:      	vinsertps	xmm11, xmm4, xmm1, 0x10 # xmm11 = xmm4[0],xmm1[0],xmm4[2,3]
      d2:      	vshufps	xmm11, xmm11, xmm11, 0xe1 # xmm11 = xmm11[1,0,2,3]
      d8:      	vinsertps	xmm12, xmm2, xmm6, 0x10 # xmm12 = xmm2[0],xmm6[0],xmm2[2,3]
      de:      	vshufps	xmm12, xmm12, xmm12, 0xe1 # xmm12 = xmm12[1,0,2,3]
      e4:      	vmulps	xmm11, xmm11, xmm12
      e9:      	vsubps	xmm10, xmm10, xmm11
      ee:      	vaddps	xmm7, xmm10, xmm7
      f2:      	vmulss	xmm3, xmm3, xmm5
      f6:      	vmulss	xmm4, xmm4, xmm6
      fa:      	vxorps	xmm5, xmm5, xmm5
      fe:      	vaddss	xmm4, xmm4, xmm5
     102:      	vmulss	xmm2, xmm8, xmm2
     106:      	vaddss	xmm2, xmm2, xmm4
     10a:      	vmulss	xmm1, xmm9, xmm1
     10e:      	vaddss	xmm1, xmm1, xmm2
     112:      	vsubss	xmm1, xmm3, xmm1
     116:      	jmp	0x128 <mag_hamilton_Quatf_dependent+0x128>
     118:      	vxorps	xmm7, xmm7, xmm7
     11c:      	vmovss	xmm1, dword ptr [rip]   # 0x124 <mag_hamilton_Quatf_dependent+0x124>
		0000000000000120:  IMAGE_REL_AMD64_REL32	__real@3f800000
     124:      	vxorps	xmm0, xmm0, xmm0
     128:      	vmovss	dword ptr [rdx], xmm0
     12c:      	vmovlps	qword ptr [rdx + 0x4], xmm7
     131:      	vmovss	dword ptr [rdx + 0xc], xmm1
     136:      	vmovaps	xmm6, xmmword ptr [rsp]
     13b:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     141:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     147:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     14d:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     153:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     159:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     15f:      	add	rsp, 0x78
     163:      	ret

0000000000000000 <dex_rotateSSE2_Quatf_independent>:
       0:      	sub	rsp, 0x28
       4:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
       a:      	vmovaps	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xba <dex_rotateSSE2_Quatf_independent+0xba>
      18:      	mov	eax, 0x8
      1d:      	nop	dword ptr [rax]
      20:      	vmovsd	xmm0, qword ptr [rcx + 2*rax + 0x4]
      26:      	vmovaps	xmm1, xmmword ptr [rcx + 2*rax - 0x10]
      2c:      	vmovss	xmm2, dword ptr [rcx + 2*rax]
      31:      	vshufps	xmm3, xmm0, xmm2, 0x4   # xmm3 = xmm0[0,1],xmm2[0,0]
      36:      	vshufps	xmm4, xmm1, xmm1, 0xc9  # xmm4 = xmm1[1,2,0,3]
      3b:      	vshufps	xmm0, xmm0, xmm2, 0x1   # xmm0 = xmm0[1,0],xmm2[0,0]
      40:      	vshufps	xmm0, xmm0, xmm0, 0xd8  # xmm0 = xmm0[0,2,1,3]
      45:      	vshufps	xmm2, xmm1, xmm1, 0xd2  # xmm2 = xmm1[2,0,1,3]
      4a:      	vmulps	xmm4, xmm4, xmm0
      4e:      	vmulps	xmm2, xmm2, xmm3
      52:      	vsubps	xmm2, xmm2, xmm4
      56:      	vaddss	xmm4, xmm2, xmm2
      5a:      	vaddps	xmm2, xmm2, xmm2
      5e:      	vshufps	xmm5, xmm2, xmm2, 0xe9  # xmm5 = xmm2[1,2,2,3]
      63:      	vbroadcastss	xmm6, dword ptr [rcx + 2*rax + 0xc]
      6a:      	vmulss	xmm7, xmm6, xmm4
      6e:      	vmulps	xmm6, xmm6, xmm5
      72:      	vmovlhps	xmm7, xmm7, xmm6        # xmm7 = xmm7[0],xmm6[0]
      76:      	vshufps	xmm6, xmm7, xmm6, 0xd8  # xmm6 = xmm7[0,2],xmm6[1,3]
      7b:      	vaddps	xmm1, xmm1, xmm6
      7f:      	vinsertps	xmm5, xmm5, xmm4, 0x20 # xmm5 = xmm5[0,1],xmm4[0],xmm5[3]
      85:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
      8b:      	vshufps	xmm2, xmm4, xmm2, 0xd2  # xmm2 = xmm4[2,0],xmm2[1,3]
      90:      	vmulps	xmm0, xmm0, xmm5
      94:      	vmulps	xmm2, xmm3, xmm2
      98:      	vsubps	xmm0, xmm2, xmm0
      9c:      	vaddps	xmm0, xmm1, xmm0
      a0:      	vmovlps	qword ptr [rdx + rax - 0x8], xmm0
      a6:      	vextractps	dword ptr [rdx + rax], xmm0, 0x2
      ad:      	add	rax, 0x10
      b1:      	dec	r8
      b4:      	jne	0x20 <dex_rotateSSE2_Quatf_independent+0x20>
      ba:      	vmovaps	xmm6, xmmword ptr [rsp]
      bf:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      c5:      	add	rsp, 0x28
      c9:      	ret

0000000000000000 <mag_rotateSSE2_Quatf_independent>:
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
      52:      	je	0x16a <mag_rotateSSE2_Quatf_independent+0x16a>
      58:      	cmp	r8, 0x8
      5c:      	jb	0x82 <mag_rotateSSE2_Quatf_independent+0x82>
      5e:      	mov	rax, r8
      61:      	shl	rax, 0x5
      65:      	add	rax, rcx
      68:      	cmp	rdx, rax
      6b:      	jae	0x1bd <mag_rotateSSE2_Quatf_independent+0x1bd>
      71:      	lea	rax, [r8 + 2*r8]
      75:      	lea	rax, [rdx + 4*rax]
      79:      	cmp	rcx, rax
      7c:      	jae	0x1bd <mag_rotateSSE2_Quatf_independent+0x1bd>
      82:      	xor	eax, eax
      84:      	mov	r9, rax
      87:      	shl	r9, 0x5
      8b:      	add	rcx, r9
      8e:      	add	rcx, 0x1c
      92:      	lea	r9, [rax + 2*rax]
      96:      	lea	rdx, [rdx + 4*r9]
      9a:      	add	rdx, 0x8
      9e:      	sub	r8, rax
      a1:      	nop	word ptr cs:[rax + rax]
      b0:      	vmovss	xmm0, dword ptr [rcx - 0x14]
      b5:      	vmovss	xmm1, dword ptr [rcx - 0xc]
      ba:      	vmovsd	xmm2, qword ptr [rcx - 0x1c]
      bf:      	vmovsd	xmm3, qword ptr [rcx - 0x8]
      c4:      	vbroadcastss	xmm4, xmm2
      c9:      	vblendps	xmm4, xmm4, xmm0, 0x1   # xmm4 = xmm0[0],xmm4[1,2,3]
      cf:      	vmulps	xmm5, xmm4, xmm3
      d3:      	vinsertps	xmm4, xmm4, xmm2, 0x50 # xmm4 = xmm4[0],xmm2[1],xmm4[2,3]
      d9:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
      de:      	vmovshdup	xmm6, xmm3      # xmm6 = xmm3[1,1,3,3]
      e2:      	vinsertps	xmm6, xmm6, xmm1, 0x10 # xmm6 = xmm6[0],xmm1[0],xmm6[2,3]
      e8:      	vmulps	xmm4, xmm4, xmm6
      ec:      	vsubps	xmm4, xmm5, xmm4
      f0:      	vmovshdup	xmm5, xmm2      # xmm5 = xmm2[1,1,3,3]
      f4:      	vmulss	xmm5, xmm5, xmm1
      f8:      	vmulss	xmm7, xmm2, xmm3
      fc:      	vsubss	xmm5, xmm5, xmm7
     100:      	vaddps	xmm4, xmm4, xmm4
     104:      	vaddss	xmm5, xmm5, xmm5
     108:      	vbroadcastss	xmm7, dword ptr [rcx]
     10d:      	vmulps	xmm8, xmm7, xmm4
     111:      	vmulss	xmm7, xmm7, xmm5
     115:      	vaddps	xmm2, xmm8, xmm2
     119:      	vaddss	xmm0, xmm0, xmm7
     11d:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     121:      	vmulps	xmm7, xmm3, xmm7
     125:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     12b:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     130:      	vmulps	xmm5, xmm6, xmm5
     134:      	vsubps	xmm5, xmm7, xmm5
     138:      	vaddps	xmm2, xmm2, xmm5
     13c:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     140:      	vmulss	xmm1, xmm1, xmm5
     144:      	vmulss	xmm3, xmm3, xmm4
     148:      	vsubss	xmm1, xmm1, xmm3
     14c:      	vaddss	xmm0, xmm0, xmm1
     150:      	vmovlps	qword ptr [rdx - 0x8], xmm2
     155:      	vmovss	dword ptr [rdx], xmm0
     159:      	add	rcx, 0x20
     15d:      	add	rdx, 0xc
     161:      	dec	r8
     164:      	jne	0xb0 <mag_rotateSSE2_Quatf_independent+0xb0>
     16a:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     170:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     176:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     17c:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     182:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     188:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     18e:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     197:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     1a0:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     1a9:      	vmovaps	xmm15, xmmword ptr [rsp + 0xb0]
     1b2:      	add	rsp, 0xc8
     1b9:      	vzeroupper
     1bc:      	ret
     1bd:      	mov	rax, r8
     1c0:      	and	rax, -0x8
     1c4:      	mov	r9, rax
     1c7:      	mov	r10, rdx
     1ca:      	mov	r11, rcx
     1cd:      	nop	dword ptr [rax]
     1d0:      	vmovups	ymm0, ymmword ptr [r11 + 0x60]
     1d6:      	vmovups	ymmword ptr [rsp], ymm0
     1db:      	vmovups	ymm1, ymmword ptr [r11 + 0x40]
     1e1:      	vmovups	ymm2, ymmword ptr [r11 + 0x20]
     1e7:      	vmovups	ymm4, ymmword ptr [r11]
     1ec:      	vmovups	xmm6, xmmword ptr [r11 + 0xa0]
     1f5:      	vmovups	xmm7, xmmword ptr [r11 + 0x80]
     1fe:      	vunpcklps	xmm3, xmm7, xmm6 # xmm3 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     202:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
     208:      	vmovups	xmm8, xmmword ptr [r11 + 0xc0]
     211:      	vmovups	xmm11, xmmword ptr [r11 + 0xe0]
     21a:      	vmovlhps	xmm5, xmm11, xmm8       # xmm5 = xmm11[0],xmm8[0]
     21f:      	vshufps	xmm5, xmm5, xmm5, 0x24  # xmm5 = xmm5[0,1,2,0]
     224:      	vinsertf128	ymm5, ymm0, xmm5, 0x1
     22a:      	vblendps	ymm3, ymm3, ymm5, 0xc0  # ymm3 = ymm3[0,1,2,3,4,5],ymm5[6,7]
     230:      	vmovups	xmm13, xmmword ptr [r11]
     235:      	vmovups	xmm14, xmmword ptr [r11 + 0x20]
     23b:      	vmovups	xmm15, xmmword ptr [r11 + 0x40]
     241:      	vmovups	xmm0, xmmword ptr [r11 + 0x60]
     247:      	vmovlhps	xmm5, xmm0, xmm15       # xmm5 = xmm0[0],xmm15[0]
     24c:      	vunpcklps	xmm9, xmm13, xmm14 # xmm9 = xmm13[0],xmm14[0],xmm13[1],xmm14[1]
     251:      	vshufps	xmm5, xmm9, xmm5, 0x24  # xmm5 = xmm9[0,1],xmm5[2,0]
     256:      	vblendps	ymm3, ymm3, ymm5, 0xf   # ymm3 = ymm5[0,1,2,3],ymm3[4,5,6,7]
     25c:      	vunpcklps	xmm5, xmm8, xmm11 # xmm5 = xmm8[0],xmm11[0],xmm8[1],xmm11[1]
     261:      	vinsertf128	ymm5, ymm0, xmm5, 0x1
     267:      	vinsertps	xmm9, xmm6, xmm7, 0x4c # xmm9 = xmm7[1],xmm6[1],zero,zero
     26d:      	vinsertf128	ymm9, ymm0, xmm9, 0x1
     273:      	vblendps	ymm5, ymm9, ymm5, 0xc0  # ymm5 = ymm9[0,1,2,3,4,5],ymm5[6,7]
     279:      	vunpcklps	xmm9, xmm15, xmm0 # xmm9 = xmm15[0],xmm0[0],xmm15[1],xmm0[1]
     27d:      	vinsertps	xmm10, xmm14, xmm13, 0x4c # xmm10 = xmm13[1],xmm14[1],zero,zero
     283:      	vblendps	xmm10, xmm9, xmm10, 0x3 # xmm10 = xmm10[0,1],xmm9[2,3]
     289:      	vmovups	ymm9, ymmword ptr [r11 + 0xa0]
     292:      	vblendps	ymm5, ymm5, ymm10, 0xf  # ymm5 = ymm10[0,1,2,3],ymm5[4,5,6,7]
     298:      	vmovups	ymm10, ymmword ptr [r11 + 0x80]
     2a1:      	vinsertps	xmm8, xmm8, xmm11, 0xb3 # xmm8 = zero,zero,xmm8[2],xmm11[2]
     2a7:      	vmovups	ymm11, ymmword ptr [r11 + 0xc0]
     2b0:      	vunpckhps	xmm6, xmm7, xmm6 # xmm6 = xmm7[2],xmm6[2],xmm7[3],xmm6[3]
     2b4:      	vmovups	ymm12, ymmword ptr [r11 + 0xe0]
     2bd:      	vinsertf128	ymm7, ymm0, xmm8, 0x1
     2c3:      	vinsertf128	ymm6, ymm0, xmm6, 0x1
     2c9:      	vblendps	ymm6, ymm6, ymm7, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm7[6,7]
     2cf:      	vinsertps	xmm0, xmm15, xmm0, 0xb3 # xmm0 = zero,zero,xmm15[2],xmm0[2]
     2d5:      	vunpckhps	xmm7, xmm13, xmm14 # xmm7 = xmm13[2],xmm14[2],xmm13[3],xmm14[3]
     2da:      	vblendps	xmm0, xmm0, xmm7, 0x3   # xmm0 = xmm7[0,1],xmm0[2,3]
     2e0:      	vblendps	ymm6, ymm6, ymm0, 0xf   # ymm6 = ymm0[0,1,2,3],ymm6[4,5,6,7]
     2e6:      	vunpcklpd	ymm0, ymm12, ymm11 # ymm0 = ymm12[0],ymm11[0],ymm12[2],ymm11[2]
     2eb:      	vunpcklps	ymm7, ymm10, ymm9 # ymm7 = ymm10[0],ymm9[0],ymm10[1],ymm9[1],ymm10[4],ymm9[4],ymm10[5],ymm9[5]
     2f0:      	vshufps	ymm0, ymm7, ymm0, 0x24  # ymm0 = ymm7[0,1],ymm0[2,0],ymm7[4,5],ymm0[6,4]
     2f5:      	vunpcklps	ymm7, ymm4, ymm2 # ymm7 = ymm4[0],ymm2[0],ymm4[1],ymm2[1],ymm4[4],ymm2[4],ymm4[5],ymm2[5]
     2f9:      	vextractf128	xmm7, ymm7, 0x1
     2ff:      	vmovups	ymm15, ymmword ptr [rsp]
     304:      	vunpcklps	ymm8, ymm1, ymm15 # ymm8 = ymm1[0],ymm15[0],ymm1[1],ymm15[1],ymm1[4],ymm15[4],ymm1[5],ymm15[5]
     309:      	vpermpd	ymm8, ymm8, 0xaa        # ymm8 = ymm8[2,2,2,2]
     30f:      	vblendps	xmm7, xmm8, xmm7, 0x3   # xmm7 = xmm7[0,1],xmm8[2,3]
     315:      	vblendps	ymm7, ymm0, ymm7, 0xf   # ymm7 = ymm7[0,1,2,3],ymm0[4,5,6,7]
     31b:      	vunpcklps	ymm0, ymm11, ymm12 # ymm0 = ymm11[0],ymm12[0],ymm11[1],ymm12[1],ymm11[4],ymm12[4],ymm11[5],ymm12[5]
     320:      	vshufps	ymm8, ymm9, ymm10, 0x11 # ymm8 = ymm9[1,0],ymm10[1,0],ymm9[5,4],ymm10[5,4]
     326:      	vshufps	ymm0, ymm8, ymm0, 0xe2  # ymm0 = ymm8[2,0],ymm0[2,3],ymm8[6,4],ymm0[6,7]
     32b:      	vshufps	ymm8, ymm2, ymm4, 0x11  # ymm8 = ymm2[1,0],ymm4[1,0],ymm2[5,4],ymm4[5,4]
     330:      	vextractf128	xmm8, ymm8, 0x1
     336:      	vshufps	ymm13, ymm15, ymm1, 0x11 # ymm13 = ymm15[1,0],ymm1[1,0],ymm15[5,4],ymm1[5,4]
     33b:      	vshufps	ymm13, ymm13, ymm13, 0xe2 # ymm13 = ymm13[2,0,2,3,6,4,6,7]
     341:      	vpermpd	ymm13, ymm13, 0xaa      # ymm13 = ymm13[2,2,2,2]
     347:      	vshufps	xmm8, xmm8, xmm13, 0xe2 # xmm8 = xmm8[2,0],xmm13[2,3]
     34d:      	vblendps	ymm8, ymm0, ymm8, 0xf   # ymm8 = ymm8[0,1,2,3],ymm0[4,5,6,7]
     353:      	vunpckhpd	ymm0, ymm12, ymm11 # ymm0 = ymm12[1],ymm11[1],ymm12[3],ymm11[3]
     358:      	vunpckhps	ymm13, ymm10, ymm9 # ymm13 = ymm10[2],ymm9[2],ymm10[3],ymm9[3],ymm10[6],ymm9[6],ymm10[7],ymm9[7]
     35d:      	vshufps	ymm0, ymm13, ymm0, 0x24 # ymm0 = ymm13[0,1],ymm0[2,0],ymm13[4,5],ymm0[6,4]
     362:      	vunpckhps	ymm13, ymm4, ymm2 # ymm13 = ymm4[2],ymm2[2],ymm4[3],ymm2[3],ymm4[6],ymm2[6],ymm4[7],ymm2[7]
     366:      	vextractf128	xmm13, ymm13, 0x1
     36c:      	vunpckhps	ymm14, ymm1, ymm15 # ymm14 = ymm1[2],ymm15[2],ymm1[3],ymm15[3],ymm1[6],ymm15[6],ymm1[7],ymm15[7]
     371:      	vpermpd	ymm14, ymm14, 0xaa      # ymm14 = ymm14[2,2,2,2]
     377:      	vblendps	xmm13, xmm14, xmm13, 0x3 # xmm13 = xmm13[0,1],xmm14[2,3]
     37d:      	vblendps	ymm13, ymm0, ymm13, 0xf # ymm13 = ymm13[0,1,2,3],ymm0[4,5,6,7]
     383:      	vunpckhps	ymm0, ymm11, ymm12 # ymm0 = ymm11[2],ymm12[2],ymm11[3],ymm12[3],ymm11[6],ymm12[6],ymm11[7],ymm12[7]
     388:      	vshufps	ymm9, ymm9, ymm10, 0x33 # ymm9 = ymm9[3,0],ymm10[3,0],ymm9[7,4],ymm10[7,4]
     38e:      	vshufps	ymm0, ymm9, ymm0, 0xe2  # ymm0 = ymm9[2,0],ymm0[2,3],ymm9[6,4],ymm0[6,7]
     393:      	vshufps	ymm2, ymm2, ymm4, 0x33  # ymm2 = ymm2[3,0],ymm4[3,0],ymm2[7,4],ymm4[7,4]
     398:      	vextractf128	xmm2, ymm2, 0x1
     39e:      	vshufps	ymm1, ymm15, ymm1, 0x33 # ymm1 = ymm15[3,0],ymm1[3,0],ymm15[7,4],ymm1[7,4]
     3a3:      	vshufps	ymm1, ymm1, ymm1, 0xe2  # ymm1 = ymm1[2,0,2,3,6,4,6,7]
     3a8:      	vpermpd	ymm1, ymm1, 0xaa        # ymm1 = ymm1[2,2,2,2]
     3ae:      	vshufps	xmm1, xmm2, xmm1, 0xe2  # xmm1 = xmm2[2,0],xmm1[2,3]
     3b3:      	vblendps	ymm0, ymm0, ymm1, 0xf   # ymm0 = ymm1[0,1,2,3],ymm0[4,5,6,7]
     3b9:      	vmulps	ymm1, ymm8, ymm6
     3bd:      	vmulps	ymm2, ymm13, ymm5
     3c1:      	vsubps	ymm1, ymm1, ymm2
     3c5:      	vmulps	ymm2, ymm13, ymm3
     3c9:      	vmulps	ymm4, ymm6, ymm7
     3cd:      	vsubps	ymm2, ymm2, ymm4
     3d1:      	vmulps	ymm4, ymm5, ymm7
     3d5:      	vmulps	ymm9, ymm8, ymm3
     3d9:      	vsubps	ymm4, ymm4, ymm9
     3de:      	vaddps	ymm1, ymm1, ymm1
     3e2:      	vaddps	ymm2, ymm2, ymm2
     3e6:      	vaddps	ymm4, ymm4, ymm4
     3ea:      	vmulps	ymm9, ymm0, ymm1
     3ee:      	vaddps	ymm3, ymm9, ymm3
     3f2:      	vmulps	ymm9, ymm0, ymm2
     3f6:      	vmulps	ymm0, ymm0, ymm4
     3fa:      	vaddps	ymm5, ymm9, ymm5
     3fe:      	vaddps	ymm0, ymm6, ymm0
     402:      	vmulps	ymm6, ymm8, ymm4
     406:      	vmulps	ymm9, ymm13, ymm2
     40a:      	vsubps	ymm6, ymm6, ymm9
     40f:      	vaddps	ymm3, ymm3, ymm6
     413:      	vmulps	ymm6, ymm13, ymm1
     417:      	vmulps	ymm4, ymm7, ymm4
     41b:      	vsubps	ymm4, ymm6, ymm4
     41f:      	vaddps	ymm4, ymm5, ymm4
     423:      	vmulps	ymm2, ymm7, ymm2
     427:      	vmulps	ymm1, ymm8, ymm1
     42b:      	vsubps	ymm1, ymm2, ymm1
     42f:      	vaddps	ymm0, ymm0, ymm1
     433:      	vpermpd	ymm1, ymm3, 0x60        # ymm1 = ymm3[0,0,2,1]
     439:      	vshufps	xmm2, xmm4, xmm4, 0xa1  # xmm2 = xmm4[1,0,2,2]
     43e:      	vpermpd	ymm2, ymm2, 0x44        # ymm2 = ymm2[0,1,0,1]
     444:      	vblendps	ymm1, ymm1, ymm2, 0x92  # ymm1 = ymm1[0],ymm2[1],ymm1[2,3],ymm2[4],ymm1[5,6],ymm2[7]
     44a:      	vbroadcastsd	ymm2, xmm0
     44f:      	vblendps	ymm1, ymm1, ymm2, 0x24  # ymm1 = ymm1[0,1],ymm2[2],ymm1[3,4],ymm2[5],ymm1[6,7]
     455:      	vpermpd	ymm2, ymm3, 0xff        # ymm2 = ymm3[3,3,3,3]
     45b:      	vshufps	ymm5, ymm4, ymm4, 0xf9  # ymm5 = ymm4[1,2,3,3,5,6,7,7]
     460:      	vpermpd	ymm5, ymm5, 0xea        # ymm5 = ymm5[2,2,2,3]
     466:      	vblendps	ymm2, ymm5, ymm2, 0x24  # ymm2 = ymm5[0,1],ymm2[2],ymm5[3,4],ymm2[5],ymm5[6,7]
     46c:      	vpermpd	ymm5, ymm0, 0xf6        # ymm5 = ymm0[2,1,3,3]
     472:      	vblendps	ymm2, ymm2, ymm5, 0x92  # ymm2 = ymm2[0],ymm5[1],ymm2[2,3],ymm5[4],ymm2[5,6],ymm5[7]
     478:      	vshufps	ymm4, ymm4, ymm4, 0xf0  # ymm4 = ymm4[0,0,3,3,4,4,7,7]
     47d:      	vshufpd	ymm3, ymm3, ymm3, 0x1   # ymm3 = ymm3[1,0,2,2]
     482:      	vblendps	ymm3, ymm3, ymm4, 0x24  # ymm3 = ymm3[0,1],ymm4[2],ymm3[3,4],ymm4[5],ymm3[6,7]
     488:      	vshufpd	ymm0, ymm0, ymm0, 0x3   # ymm0 = ymm0[1,1,2,2]
     48d:      	vblendps	ymm0, ymm3, ymm0, 0x49  # ymm0 = ymm0[0],ymm3[1,2],ymm0[3],ymm3[4,5],ymm0[6],ymm3[7]
     493:      	vmovups	ymmword ptr [r10 + 0x20], ymm0
     499:      	vmovups	ymmword ptr [r10 + 0x40], ymm2
     49f:      	vmovups	ymmword ptr [r10], ymm1
     4a4:      	add	r11, 0x100
     4ab:      	add	r10, 0x60
     4af:      	add	r9, -0x8
     4b3:      	jne	0x1d0 <mag_rotateSSE2_Quatf_independent+0x1d0>
     4b9:      	cmp	r8, rax
     4bc:      	je	0x16a <mag_rotateSSE2_Quatf_independent+0x16a>
     4c2:      	jmp	0x84 <mag_rotateSSE2_Quatf_independent+0x84>

0000000000000000 <dex_rotate_Quatd_dependent>:
       0:      	sub	rsp, 0x68
       4:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovapd	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x145 <dex_rotate_Quatd_dependent+0x145>
      30:      	add	rcx, 0x38
      34:      	vmovsd	xmm3, qword ptr [rip]   # 0x3c <dex_rotate_Quatd_dependent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      3c:      	vmovsd	xmm0, qword ptr [rip]   # 0x44 <dex_rotate_Quatd_dependent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      44:      	vxorpd	xmm1, xmm1, xmm1
      48:      	vmovsd	xmm2, qword ptr [rip]   # 0x50 <dex_rotate_Quatd_dependent+0x50>
		000000000000004c:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      50:      	vmulsd	xmm3, xmm3, xmm0
      54:      	vaddsd	xmm3, xmm3, qword ptr [rcx - 0x38]
      59:      	vmovhpd	xmm4, xmm3, qword ptr [rcx - 0x30] # xmm4 = xmm3[0],mem[0]
      5e:      	vmovsd	xmm5, qword ptr [rcx]
      62:      	vbroadcastsd	ymm6, qword ptr [rcx - 0x28]
      68:      	vblendpd	ymm3, ymm4, ymm6, 0x4   # ymm3 = ymm4[0,1],ymm6[2],ymm4[3]
      6e:      	vbroadcastsd	ymm7, qword ptr [rcx - 0x20]
      74:      	vblendpd	ymm7, ymm3, ymm7, 0x8   # ymm7 = ymm3[0,1,2],ymm7[3]
      7a:      	vmovapd	xmm8, xmmword ptr [rcx - 0x18]
      7f:      	vbroadcastsd	ymm9, qword ptr [rcx - 0x8]
      85:      	vblendpd	ymm10, ymm8, ymm9, 0x4  # ymm10 = ymm8[0,1],ymm9[2],ymm8[3]
      8b:      	vblendpd	ymm10, ymm10, ymm1, 0x8 # ymm10 = ymm10[0,1,2],ymm1[3]
      91:      	vmulpd	ymm7, ymm10, ymm7
      95:      	vextractf128	xmm11, ymm7, 0x1
      9b:      	vaddpd	xmm7, xmm11, xmm7
      9f:      	vshufpd	xmm11, xmm7, xmm7, 0x1  # xmm11 = xmm7[1,0]
      a4:      	vaddsd	xmm7, xmm11, xmm7
      a8:      	vaddsd	xmm7, xmm7, xmm7
      ac:      	vmulsd	xmm9, xmm9, xmm7
      b0:      	vaddsd	xmm11, xmm5, xmm5
      b4:      	vmulsd	xmm5, xmm11, xmm5
      b8:      	vaddsd	xmm5, xmm5, xmm2
      bc:      	vmulsd	xmm6, xmm6, xmm5
      c0:      	vmovddup	xmm5, xmm5              # xmm5 = xmm5[0,0]
      c4:      	vmulpd	xmm4, xmm4, xmm5
      c8:      	vbroadcastsd	ymm5, xmm6
      cd:      	vblendpd	ymm4, ymm4, ymm5, 0x4   # ymm4 = ymm4[0,1],ymm5[2],ymm4[3]
      d3:      	vmovddup	xmm5, xmm7              # xmm5 = xmm7[0,0]
      d7:      	vmulpd	xmm5, xmm8, xmm5
      db:      	vbroadcastsd	ymm6, xmm9
      e0:      	vblendpd	ymm5, ymm5, ymm6, 0x4   # ymm5 = ymm5[0,1],ymm6[2],ymm5[3]
      e6:      	vaddpd	ymm4, ymm4, ymm5
      ea:      	vpermpd	ymm5, ymm10, 0xc9       # ymm5 = ymm10[1,2,0,3]
      f0:      	vpermpd	ymm6, ymm3, 0xc9        # ymm6 = ymm3[1,2,0,3]
      f6:      	vpermpd	ymm7, ymm10, 0xd2       # ymm7 = ymm10[2,0,1,3]
      fc:      	vmulpd	ymm6, ymm6, ymm7
     100:      	vpermpd	ymm3, ymm3, 0xd2        # ymm3 = ymm3[2,0,1,3]
     106:      	vmulpd	ymm3, ymm3, ymm5
     10a:      	vsubpd	ymm3, ymm3, ymm6
     10e:      	vextractf128	xmm5, ymm3, 0x1
     114:      	vmulsd	xmm5, xmm11, xmm5
     118:      	vmovddup	xmm6, xmm11             # xmm6 = xmm11[0,0]
     11d:      	vmulpd	ymm3, ymm6, ymm3
     121:      	vbroadcastsd	ymm5, xmm5
     126:      	vblendpd	ymm3, ymm3, ymm5, 0x4   # ymm3 = ymm3[0,1],ymm5[2],ymm3[3]
     12c:      	vaddpd	ymm3, ymm3, ymm4
     130:      	add	rcx, 0x40
     134:      	dec	r8
     137:      	jne	0x50 <dex_rotate_Quatd_dependent+0x50>
     13d:      	vextractf128	xmm0, ymm3, 0x1
     143:      	jmp	0x14d <dex_rotate_Quatd_dependent+0x14d>
     145:      	vxorpd	xmm3, xmm3, xmm3
     149:      	vxorpd	xmm0, xmm0, xmm0
     14d:      	vmovapd	xmmword ptr [rdx], xmm3
     151:      	vmovsd	qword ptr [rdx + 0x10], xmm0
     156:      	vmovaps	xmm6, xmmword ptr [rsp]
     15b:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     161:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     167:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     16d:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     173:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     179:      	add	rsp, 0x68
     17d:      	vzeroupper
     180:      	ret

0000000000000000 <mag_rotate_Quatd_dependent>:
       0:      	sub	rsp, 0x58
       4:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
       a:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      10:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      16:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      1c:      	vmovapd	xmmword ptr [rsp], xmm6
      21:      	test	r8, r8
      24:      	je	0xf1 <mag_rotate_Quatd_dependent+0xf1>
      2a:      	add	rcx, 0x38
      2e:      	vmovsd	xmm2, qword ptr [rip]   # 0x36 <mag_rotate_Quatd_dependent+0x36>
		0000000000000032:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      36:      	vmovsd	xmm0, qword ptr [rip]   # 0x3e <mag_rotate_Quatd_dependent+0x3e>
		000000000000003a:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      3e:      	nop
      40:      	vmovsd	xmm8, qword ptr [rcx - 0x8]
      45:      	vmovsd	xmm4, qword ptr [rcx]
      49:      	vmulsd	xmm1, xmm2, xmm0
      4d:      	vaddsd	xmm2, xmm1, qword ptr [rcx - 0x38]
      52:      	vmovupd	xmm1, xmmword ptr [rcx - 0x30]
      57:      	vmovupd	xmm3, xmmword ptr [rcx - 0x18]
      5c:      	vmovsd	xmm9, qword ptr [rcx - 0x10]
      61:      	vmulsd	xmm5, xmm9, qword ptr [rcx - 0x28]
      66:      	vmulsd	xmm6, xmm8, xmm1
      6a:      	vsubsd	xmm6, xmm5, xmm6
      6e:      	vmovddup	xmm5, qword ptr [rcx - 0x30] # xmm5 = mem[0,0]
      73:      	vblendpd	xmm7, xmm5, xmm2, 0x1   # xmm7 = xmm2[0],xmm5[1]
      79:      	vmovddup	xmm5, qword ptr [rcx - 0x18] # xmm5 = mem[0,0]
      7e:      	vblendpd	xmm5, xmm5, xmm8, 0x1   # xmm5 = xmm8[0],xmm5[1]
      84:      	vmulpd	xmm7, xmm7, xmm5
      88:      	vshufpd	xmm10, xmm1, xmm2, 0x1  # xmm10 = xmm1[1],xmm2[0]
      8d:      	vmulpd	xmm10, xmm10, xmm3
      91:      	vsubpd	xmm7, xmm7, xmm10
      96:      	vaddsd	xmm6, xmm6, xmm6
      9a:      	vaddpd	xmm7, xmm7, xmm7
      9e:      	vmulsd	xmm10, xmm4, xmm6
      a2:      	vaddsd	xmm2, xmm10, xmm2
      a6:      	vshufpd	xmm10, xmm7, xmm7, 0x1  # xmm10 = xmm7[1,0]
      ab:      	vmulsd	xmm9, xmm9, xmm10
      b0:      	vmulsd	xmm8, xmm8, xmm7
      b4:      	vsubsd	xmm8, xmm9, xmm8
      b9:      	vaddsd	xmm2, xmm8, xmm2
      bd:      	add	rcx, 0x40
      c1:      	dec	r8
      c4:      	jne	0x40 <mag_rotate_Quatd_dependent+0x40>
      ca:      	vmovddup	xmm0, xmm4              # xmm0 = xmm4[0,0]
      ce:      	vmulpd	xmm0, xmm0, xmm7
      d2:      	vunpcklpd	xmm4, xmm6, xmm7 # xmm4 = xmm6[0],xmm7[0]
      d6:      	vmulpd	xmm4, xmm5, xmm4
      da:      	vshufpd	xmm5, xmm7, xmm6, 0x1   # xmm5 = xmm7[1],xmm6[0]
      df:      	vmulpd	xmm3, xmm3, xmm5
      e3:      	vsubpd	xmm3, xmm4, xmm3
      e7:      	vaddpd	xmm0, xmm1, xmm0
      eb:      	vaddpd	xmm0, xmm0, xmm3
      ef:      	jmp	0xf9 <mag_rotate_Quatd_dependent+0xf9>
      f1:      	vxorpd	xmm0, xmm0, xmm0
      f5:      	vxorpd	xmm2, xmm2, xmm2
      f9:      	vmovsd	qword ptr [rdx], xmm2
      fd:      	vmovupd	xmmword ptr [rdx + 0x8], xmm0
     102:      	vmovaps	xmm6, xmmword ptr [rsp]
     107:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     10d:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     113:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     119:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     11f:      	add	rsp, 0x58
     123:      	ret

0000000000000000 <dex_inverse_unit_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x57 <dex_inverse_unit_Quatf8_independent+0x57>
       5:      	mov	eax, 0x60
       a:      	vbroadcastss	ymm0, dword ptr [rip] # 0x13 <dex_inverse_unit_Quatf8_independent+0x13>
		000000000000000f:  IMAGE_REL_AMD64_REL32	__real@80000000
      13:      	nop	word ptr cs:[rax + rax]
      20:      	vmovaps	ymm1, ymmword ptr [rcx + rax]
      25:      	vxorps	ymm2, ymm0, ymmword ptr [rcx + rax - 0x20]
      2b:      	vxorps	ymm3, ymm0, ymmword ptr [rcx + rax - 0x40]
      31:      	vxorps	ymm4, ymm0, ymmword ptr [rcx + rax - 0x60]
      37:      	vmovaps	ymmword ptr [rdx + rax - 0x60], ymm4
      3d:      	vmovaps	ymmword ptr [rdx + rax - 0x40], ymm3
      43:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm2
      49:      	vmovaps	ymmword ptr [rdx + rax], ymm1
      4e:      	sub	rax, -0x80
      52:      	dec	r8
      55:      	jne	0x20 <dex_inverse_unit_Quatf8_independent+0x20>
      57:      	vzeroupper
      5a:      	ret

0000000000000000 <mag_inverse_unit_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x173 <mag_inverse_unit_Quatf8_independent+0x173>
       9:      	mov	eax, 0x7c
       e:      	vbroadcastss	xmm0, dword ptr [rip] # 0x17 <mag_inverse_unit_Quatf8_independent+0x17>
		0000000000000013:  IMAGE_REL_AMD64_REL32	__real@80000000
      17:      	mov	r9d, 0x80000000
      1d:      	nop	dword ptr [rax]
      20:      	vmovss	xmm1, dword ptr [rcx + rax - 0x70]
      26:      	vmovsd	xmm2, qword ptr [rcx + rax - 0x7c]
      2c:      	vxorps	xmm2, xmm2, xmm0
      30:      	mov	r10d, dword ptr [rcx + rax - 0x74]
      35:      	xor	r10d, r9d
      38:      	vmovlps	qword ptr [rdx + rax - 0x7c], xmm2
      3e:      	mov	dword ptr [rdx + rax - 0x74], r10d
      43:      	vmovss	dword ptr [rdx + rax - 0x70], xmm1
      49:      	vmovss	xmm1, dword ptr [rcx + rax - 0x60]
      4f:      	vmovsd	xmm2, qword ptr [rcx + rax - 0x6c]
      55:      	vxorps	xmm2, xmm2, xmm0
      59:      	mov	r10d, dword ptr [rcx + rax - 0x64]
      5e:      	xor	r10d, r9d
      61:      	vmovlps	qword ptr [rdx + rax - 0x6c], xmm2
      67:      	mov	dword ptr [rdx + rax - 0x64], r10d
      6c:      	vmovss	dword ptr [rdx + rax - 0x60], xmm1
      72:      	vmovss	xmm1, dword ptr [rcx + rax - 0x50]
      78:      	vmovsd	xmm2, qword ptr [rcx + rax - 0x5c]
      7e:      	vxorps	xmm2, xmm2, xmm0
      82:      	mov	r10d, dword ptr [rcx + rax - 0x54]
      87:      	xor	r10d, r9d
      8a:      	vmovlps	qword ptr [rdx + rax - 0x5c], xmm2
      90:      	mov	dword ptr [rdx + rax - 0x54], r10d
      95:      	vmovss	dword ptr [rdx + rax - 0x50], xmm1
      9b:      	vmovss	xmm1, dword ptr [rcx + rax - 0x40]
      a1:      	vmovsd	xmm2, qword ptr [rcx + rax - 0x4c]
      a7:      	vxorps	xmm2, xmm2, xmm0
      ab:      	mov	r10d, dword ptr [rcx + rax - 0x44]
      b0:      	xor	r10d, r9d
      b3:      	vmovlps	qword ptr [rdx + rax - 0x4c], xmm2
      b9:      	mov	dword ptr [rdx + rax - 0x44], r10d
      be:      	vmovss	dword ptr [rdx + rax - 0x40], xmm1
      c4:      	vmovss	xmm1, dword ptr [rcx + rax - 0x30]
      ca:      	vmovsd	xmm2, qword ptr [rcx + rax - 0x3c]
      d0:      	vxorps	xmm2, xmm2, xmm0
      d4:      	mov	r10d, dword ptr [rcx + rax - 0x34]
      d9:      	xor	r10d, r9d
      dc:      	vmovlps	qword ptr [rdx + rax - 0x3c], xmm2
      e2:      	mov	dword ptr [rdx + rax - 0x34], r10d
      e7:      	vmovss	dword ptr [rdx + rax - 0x30], xmm1
      ed:      	vmovss	xmm1, dword ptr [rcx + rax - 0x20]
      f3:      	vmovsd	xmm2, qword ptr [rcx + rax - 0x2c]
      f9:      	vxorps	xmm2, xmm2, xmm0
      fd:      	mov	r10d, dword ptr [rcx + rax - 0x24]
     102:      	xor	r10d, r9d
     105:      	vmovlps	qword ptr [rdx + rax - 0x2c], xmm2
     10b:      	mov	dword ptr [rdx + rax - 0x24], r10d
     110:      	vmovss	dword ptr [rdx + rax - 0x20], xmm1
     116:      	vmovss	xmm1, dword ptr [rcx + rax - 0x10]
     11c:      	vmovsd	xmm2, qword ptr [rcx + rax - 0x1c]
     122:      	vxorps	xmm2, xmm2, xmm0
     126:      	mov	r10d, dword ptr [rcx + rax - 0x14]
     12b:      	xor	r10d, r9d
     12e:      	vmovlps	qword ptr [rdx + rax - 0x1c], xmm2
     134:      	mov	dword ptr [rdx + rax - 0x14], r10d
     139:      	vmovss	dword ptr [rdx + rax - 0x10], xmm1
     13f:      	vmovss	xmm1, dword ptr [rcx + rax]
     144:      	vmovsd	xmm2, qword ptr [rcx + rax - 0xc]
     14a:      	vxorps	xmm2, xmm2, xmm0
     14e:      	mov	r10d, dword ptr [rcx + rax - 0x4]
     153:      	xor	r10d, r9d
     156:      	vmovlps	qword ptr [rdx + rax - 0xc], xmm2
     15c:      	mov	dword ptr [rdx + rax - 0x4], r10d
     161:      	vmovss	dword ptr [rdx + rax], xmm1
     166:      	sub	rax, -0x80
     16a:      	dec	r8
     16d:      	jne	0x20 <mag_inverse_unit_Quatf8_independent+0x20>
     173:      	ret

0000000000000000 <dex_inverse_Quatf_independent>:
       0:      	sub	rsp, 0x18
       4:      	vmovaps	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x8d <dex_inverse_Quatf_independent+0x8d>
       e:      	xor	eax, eax
      10:      	vbroadcastss	xmm0, dword ptr [rip] # 0x19 <dex_inverse_Quatf_independent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@80000000
      19:      	nop	dword ptr [rax]
      20:      	vmovsd	xmm1, qword ptr [rcx + rax + 0x4]
      26:      	vmovss	xmm2, dword ptr [rcx + rax]
      2b:      	vmovlhps	xmm3, xmm2, xmm1        # xmm3 = xmm2[0],xmm1[0]
      2f:      	vshufps	xmm3, xmm3, xmm1, 0xd8  # xmm3 = xmm3[0,2],xmm1[1,3]
      34:      	vmovss	xmm4, dword ptr [rcx + rax + 0xc]
      3a:      	vinsertps	xmm3, xmm3, xmm4, 0x30 # xmm3 = xmm3[0,1,2],xmm4[0]
      40:      	vmulps	xmm3, xmm3, xmmword ptr [rcx + rax]
      45:      	vxorps	xmm2, xmm2, xmm0
      49:      	vshufps	xmm5, xmm3, xmm3, 0xff  # xmm5 = xmm3[3,3,3,3]
      4e:      	vmovshdup	xmm6, xmm3      # xmm6 = xmm3[1,1,3,3]
      52:      	vaddss	xmm6, xmm3, xmm6
      56:      	vshufpd	xmm3, xmm3, xmm3, 0x1   # xmm3 = xmm3[1,0]
      5b:      	vaddss	xmm3, xmm3, xmm6
      5f:      	vbroadcastss	xmm3, xmm3
      64:      	vaddps	xmm3, xmm5, xmm3
      68:      	vxorps	xmm1, xmm1, xmm0
      6c:      	vmovlhps	xmm2, xmm2, xmm1        # xmm2 = xmm2[0],xmm1[0]
      70:      	vshufps	xmm1, xmm2, xmm1, 0xd8  # xmm1 = xmm2[0,2],xmm1[1,3]
      75:      	vinsertps	xmm1, xmm1, xmm4, 0x30 # xmm1 = xmm1[0,1,2],xmm4[0]
      7b:      	vdivps	xmm1, xmm1, xmm3
      7f:      	vmovaps	xmmword ptr [rdx + rax], xmm1
      84:      	add	rax, 0x10
      88:      	dec	r8
      8b:      	jne	0x20 <dex_inverse_Quatf_independent+0x20>
      8d:      	vmovaps	xmm6, xmmword ptr [rsp]
      92:      	add	rsp, 0x18
      96:      	ret

0000000000000000 <mag_inverse_Quatf_independent>:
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
      52:      	je	0xfc <mag_inverse_Quatf_independent+0xfc>
      58:      	cmp	r8, 0x8
      5c:      	jb	0x82 <mag_inverse_Quatf_independent+0x82>
      5e:      	mov	rax, r8
      61:      	shl	rax, 0x4
      65:      	lea	r9, [rdx + rax]
      69:      	add	rax, rcx
      6c:      	cmp	rdx, rax
      6f:      	setb	al
      72:      	cmp	rcx, r9
      75:      	setb	r9b
      79:      	test	al, r9b
      7c:      	je	0x14f <mag_inverse_Quatf_independent+0x14f>
      82:      	xor	eax, eax
      84:      	sub	r8, rax
      87:      	shl	rax, 0x4
      8b:      	vbroadcastss	xmm0, dword ptr [rip] # 0x94 <mag_inverse_Quatf_independent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@80000000
      94:      	nop	word ptr cs:[rax + rax]
      a0:      	vmovss	xmm1, dword ptr [rcx + rax + 0x8]
      a6:      	vmovss	xmm2, dword ptr [rcx + rax + 0xc]
      ac:      	vmulss	xmm3, xmm1, xmm1
      b0:      	vmulss	xmm4, xmm2, xmm2
      b4:      	vmovsd	xmm5, qword ptr [rcx + rax]
      b9:      	vmulps	xmm6, xmm5, xmm5
      bd:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
      c1:      	vaddss	xmm6, xmm6, xmm7
      c5:      	vaddss	xmm3, xmm6, xmm3
      c9:      	vaddss	xmm3, xmm3, xmm4
      cd:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
      d1:      	vxorps	xmm1, xmm1, xmm0
      d5:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
      db:      	vxorps	xmm2, xmm5, xmm0
      df:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
      e5:      	vbroadcastss	xmm2, xmm3
      ea:      	vdivps	xmm1, xmm1, xmm2
      ee:      	vmovups	xmmword ptr [rdx + rax], xmm1
      f3:      	add	rax, 0x10
      f7:      	dec	r8
      fa:      	jne	0xa0 <mag_inverse_Quatf_independent+0xa0>
      fc:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     102:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     108:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     10e:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     114:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     11a:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     120:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     129:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     132:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     13b:      	vmovaps	xmm15, xmmword ptr [rsp + 0xb0]
     144:      	add	rsp, 0xc8
     14b:      	vzeroupper
     14e:      	ret
     14f:      	mov	rax, r8
     152:      	and	rax, -0x8
     156:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x15f <mag_inverse_Quatf_independent+0x15f>
		000000000000015b:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     15f:      	vmovups	ymmword ptr [rsp], ymm0
     164:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x16d <mag_inverse_Quatf_independent+0x16d>
		0000000000000169:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     16d:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x176 <mag_inverse_Quatf_independent+0x176>
		0000000000000172:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     176:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x17f <mag_inverse_Quatf_independent+0x17f>
		000000000000017b:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     17f:      	xor	r9d, r9d
     182:      	vbroadcastss	ymm4, dword ptr [rip] # 0x18b <mag_inverse_Quatf_independent+0x18b>
		0000000000000187:  IMAGE_REL_AMD64_REL32	__real@80000000
     18b:      	mov	r10, rax
     18e:      	nop
     190:      	vmovups	ymm5, ymmword ptr [rcx + r9]
     196:      	vmovups	ymm7, ymmword ptr [rcx + r9 + 0x20]
     19d:      	vmovups	ymm6, ymmword ptr [rcx + r9 + 0x40]
     1a4:      	vmovups	ymm8, ymmword ptr [rcx + r9 + 0x60]
     1ab:      	vmovups	ymm0, ymmword ptr [rsp]
     1b0:      	vpermps	ymm9, ymm0, ymm8
     1b5:      	vpermps	ymm10, ymm0, ymm6
     1ba:      	vblendps	ymm9, ymm10, ymm9, 0xc0 # ymm9 = ymm10[0,1,2,3,4,5],ymm9[6,7]
     1c0:      	vmovups	xmm10, xmmword ptr [rcx + r9]
     1c6:      	vmovups	xmm11, xmmword ptr [rcx + r9 + 0x10]
     1cd:      	vmovups	xmm12, xmmword ptr [rcx + r9 + 0x20]
     1d4:      	vunpcklps	xmm13, xmm10, xmm11 # xmm13 = xmm10[0],xmm11[0],xmm10[1],xmm11[1]
     1d9:      	vpermps	ymm14, ymm0, ymm7
     1de:      	vblendps	xmm13, xmm14, xmm13, 0x3 # xmm13 = xmm13[0,1],xmm14[2,3]
     1e4:      	vblendps	ymm9, ymm13, ymm9, 0xf0 # ymm9 = ymm13[0,1,2,3],ymm9[4,5,6,7]
     1ea:      	vpermps	ymm13, ymm1, ymm8
     1ef:      	vpermps	ymm14, ymm1, ymm6
     1f4:      	vblendps	ymm13, ymm14, ymm13, 0xc0 # ymm13 = ymm14[0,1,2,3,4,5],ymm13[6,7]
     1fa:      	vmovups	xmm14, xmmword ptr [rcx + r9 + 0x30]
     201:      	vunpcklps	xmm15, xmm12, xmm14 # xmm15 = xmm12[0],xmm14[0],xmm12[1],xmm14[1]
     206:      	vpermps	ymm0, ymm1, ymm5
     20b:      	vblendps	xmm0, xmm15, xmm0, 0x3  # xmm0 = xmm0[0,1],xmm15[2,3]
     211:      	vblendps	ymm0, ymm0, ymm13, 0xf0 # ymm0 = ymm0[0,1,2,3],ymm13[4,5,6,7]
     217:      	vpermps	ymm13, ymm2, ymm8
     21c:      	vpermps	ymm15, ymm2, ymm6
     221:      	vblendps	ymm13, ymm15, ymm13, 0xc0 # ymm13 = ymm15[0,1,2,3,4,5],ymm13[6,7]
     227:      	vunpckhps	xmm10, xmm10, xmm11 # xmm10 = xmm10[2],xmm11[2],xmm10[3],xmm11[3]
     22c:      	vpermps	ymm7, ymm2, ymm7
     231:      	vblendps	xmm7, xmm7, xmm10, 0x3  # xmm7 = xmm10[0,1],xmm7[2,3]
     237:      	vblendps	ymm7, ymm7, ymm13, 0xf0 # ymm7 = ymm7[0,1,2,3],ymm13[4,5,6,7]
     23d:      	vpermps	ymm8, ymm3, ymm8
     242:      	vpermps	ymm6, ymm3, ymm6
     247:      	vblendps	ymm6, ymm6, ymm8, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm8[6,7]
     24d:      	vunpckhps	xmm8, xmm12, xmm14 # xmm8 = xmm12[2],xmm14[2],xmm12[3],xmm14[3]
     252:      	vpermps	ymm5, ymm3, ymm5
     257:      	vblendps	xmm5, xmm8, xmm5, 0x3   # xmm5 = xmm5[0,1],xmm8[2,3]
     25d:      	vblendps	ymm5, ymm5, ymm6, 0xf0  # ymm5 = ymm5[0,1,2,3],ymm6[4,5,6,7]
     263:      	vxorps	ymm6, ymm9, ymm4
     267:      	vmulps	ymm8, ymm9, ymm9
     26c:      	vmulps	ymm9, ymm0, ymm0
     270:      	vaddps	ymm8, ymm8, ymm9
     275:      	vmulps	ymm9, ymm7, ymm7
     279:      	vaddps	ymm8, ymm8, ymm9
     27e:      	vmulps	ymm9, ymm5, ymm5
     282:      	vaddps	ymm8, ymm8, ymm9
     287:      	vdivps	ymm6, ymm6, ymm8
     28c:      	vxorps	ymm0, ymm0, ymm4
     290:      	vdivps	ymm0, ymm0, ymm8
     295:      	vxorps	ymm7, ymm7, ymm4
     299:      	vdivps	ymm7, ymm7, ymm8
     29e:      	vdivps	ymm5, ymm5, ymm8
     2a3:      	vunpcklps	xmm8, xmm7, xmm5 # xmm8 = xmm7[0],xmm5[0],xmm7[1],xmm5[1]
     2a7:      	vpermpd	ymm8, ymm8, 0x60        # ymm8 = ymm8[0,0,2,1]
     2ad:      	vunpcklps	xmm9, xmm6, xmm0 # xmm9 = xmm6[0],xmm0[0],xmm6[1],xmm0[1]
     2b1:      	vpermpd	ymm9, ymm9, 0xd4        # ymm9 = ymm9[0,1,1,3]
     2b7:      	vblendps	ymm8, ymm9, ymm8, 0xcc  # ymm8 = ymm9[0,1],ymm8[2,3],ymm9[4,5],ymm8[6,7]
     2bd:      	vunpckhps	xmm9, xmm7, xmm5 # xmm9 = xmm7[2],xmm5[2],xmm7[3],xmm5[3]
     2c1:      	vpermpd	ymm9, ymm9, 0x60        # ymm9 = ymm9[0,0,2,1]
     2c7:      	vunpckhps	xmm10, xmm6, xmm0 # xmm10 = xmm6[2],xmm0[2],xmm6[3],xmm0[3]
     2cb:      	vpermpd	ymm10, ymm10, 0xd4      # ymm10 = ymm10[0,1,1,3]
     2d1:      	vblendps	ymm9, ymm10, ymm9, 0xcc # ymm9 = ymm10[0,1],ymm9[2,3],ymm10[4,5],ymm9[6,7]
     2d7:      	vunpckhps	ymm10, ymm7, ymm5 # ymm10 = ymm7[2],ymm5[2],ymm7[3],ymm5[3],ymm7[6],ymm5[6],ymm7[7],ymm5[7]
     2db:      	vpermpd	ymm10, ymm10, 0xe8      # ymm10 = ymm10[0,2,2,3]
     2e1:      	vunpckhps	ymm11, ymm6, ymm0 # ymm11 = ymm6[2],ymm0[2],ymm6[3],ymm0[3],ymm6[6],ymm0[6],ymm6[7],ymm0[7]
     2e5:      	vpermpd	ymm11, ymm11, 0xf6      # ymm11 = ymm11[2,1,3,3]
     2eb:      	vblendps	ymm10, ymm11, ymm10, 0xcc # ymm10 = ymm11[0,1],ymm10[2,3],ymm11[4,5],ymm10[6,7]
     2f1:      	vunpcklps	ymm5, ymm7, ymm5 # ymm5 = ymm7[0],ymm5[0],ymm7[1],ymm5[1],ymm7[4],ymm5[4],ymm7[5],ymm5[5]
     2f5:      	vunpcklps	ymm0, ymm6, ymm0 # ymm0 = ymm6[0],ymm0[0],ymm6[1],ymm0[1],ymm6[4],ymm0[4],ymm6[5],ymm0[5]
     2f9:      	vpermpd	ymm5, ymm5, 0xe8        # ymm5 = ymm5[0,2,2,3]
     2ff:      	vpermpd	ymm0, ymm0, 0xf6        # ymm0 = ymm0[2,1,3,3]
     305:      	vblendps	ymm0, ymm0, ymm5, 0xcc  # ymm0 = ymm0[0,1],ymm5[2,3],ymm0[4,5],ymm5[6,7]
     30b:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm0
     312:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm10
     319:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm9
     320:      	vmovups	ymmword ptr [rdx + r9], ymm8
     326:      	sub	r9, -0x80
     32a:      	add	r10, -0x8
     32e:      	jne	0x190 <mag_inverse_Quatf_independent+0x190>
     334:      	cmp	r8, rax
     337:      	je	0xfc <mag_inverse_Quatf_independent+0xfc>
     33d:      	jmp	0x84 <mag_inverse_Quatf_independent+0x84>

0000000000000000 <dex_inverse_Quatf_dependent>:
       0:      	sub	rsp, 0x28
       4:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
       a:      	vmovaps	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xaa <dex_inverse_Quatf_dependent+0xaa>
      18:      	vmovss	xmm2, dword ptr [rip]   # 0x20 <dex_inverse_Quatf_dependent+0x20>
		000000000000001c:  IMAGE_REL_AMD64_REL32	__real@3e800000
      20:      	vmovss	xmm0, dword ptr [rip]   # 0x28 <dex_inverse_Quatf_dependent+0x28>
		0000000000000024:  IMAGE_REL_AMD64_REL32	__real@3c800000
      28:      	vbroadcastss	xmm1, dword ptr [rip] # 0x31 <dex_inverse_Quatf_dependent+0x31>
		000000000000002d:  IMAGE_REL_AMD64_REL32	__real@80000000
      31:      	nop	word ptr cs:[rax + rax]
      40:      	vmulss	xmm2, xmm2, xmm0
      44:      	vaddss	xmm2, xmm2, dword ptr [rcx]
      48:      	vmovsd	xmm3, qword ptr [rcx + 0x4]
      4d:      	vmovlhps	xmm4, xmm2, xmm3        # xmm4 = xmm2[0],xmm3[0]
      51:      	vshufps	xmm4, xmm4, xmm3, 0xd8  # xmm4 = xmm4[0,2],xmm3[1,3]
      56:      	vmovss	xmm5, dword ptr [rcx + 0xc]
      5b:      	vinsertps	xmm4, xmm4, xmm5, 0x30 # xmm4 = xmm4[0,1,2],xmm5[0]
      61:      	vxorps	xmm2, xmm2, xmm1
      65:      	vmulps	xmm4, xmm4, xmm4
      69:      	vshufps	xmm6, xmm4, xmm4, 0xff  # xmm6 = xmm4[3,3,3,3]
      6e:      	vmovshdup	xmm7, xmm4      # xmm7 = xmm4[1,1,3,3]
      72:      	vaddss	xmm7, xmm4, xmm7
      76:      	vshufpd	xmm4, xmm4, xmm4, 0x1   # xmm4 = xmm4[1,0]
      7b:      	vaddss	xmm4, xmm4, xmm7
      7f:      	vbroadcastss	xmm4, xmm4
      84:      	vaddps	xmm4, xmm6, xmm4
      88:      	vxorps	xmm3, xmm3, xmm1
      8c:      	vmovlhps	xmm2, xmm2, xmm3        # xmm2 = xmm2[0],xmm3[0]
      90:      	vshufps	xmm2, xmm2, xmm3, 0xd8  # xmm2 = xmm2[0,2],xmm3[1,3]
      95:      	vinsertps	xmm2, xmm2, xmm5, 0x30 # xmm2 = xmm2[0,1,2],xmm5[0]
      9b:      	vdivps	xmm2, xmm2, xmm4
      9f:      	add	rcx, 0x10
      a3:      	dec	r8
      a6:      	jne	0x40 <dex_inverse_Quatf_dependent+0x40>
      a8:      	jmp	0xb2 <dex_inverse_Quatf_dependent+0xb2>
      aa:      	vmovaps	xmm2, xmmword ptr [rip] # 0xb2 <dex_inverse_Quatf_dependent+0xb2>
		00000000000000ae:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      b2:      	vmovaps	xmmword ptr [rdx], xmm2
      b6:      	vmovaps	xmm6, xmmword ptr [rsp]
      bb:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      c1:      	add	rsp, 0x28
      c5:      	ret

0000000000000000 <mag_inverse_Quatf_dependent>:
       0:      	sub	rsp, 0x18
       4:      	vmovaps	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0xab <mag_inverse_Quatf_dependent+0xab>
      12:      	add	rcx, 0x8
      16:      	vmovss	xmm2, dword ptr [rip]   # 0x1e <mag_inverse_Quatf_dependent+0x1e>
		000000000000001a:  IMAGE_REL_AMD64_REL32	__real@3e800000
      1e:      	vmovss	xmm0, dword ptr [rip]   # 0x26 <mag_inverse_Quatf_dependent+0x26>
		0000000000000022:  IMAGE_REL_AMD64_REL32	__real@3c800000
      26:      	vbroadcastss	xmm1, dword ptr [rip] # 0x2f <mag_inverse_Quatf_dependent+0x2f>
		000000000000002b:  IMAGE_REL_AMD64_REL32	__real@80000000
      2f:      	nop
      30:      	vmovss	xmm3, dword ptr [rcx - 0x4]
      35:      	vmulss	xmm2, xmm2, xmm0
      39:      	vaddss	xmm2, xmm2, dword ptr [rcx - 0x8]
      3e:      	vxorps	xmm6, xmm2, xmm1
      42:      	vmulss	xmm2, xmm2, xmm2
      46:      	vmulss	xmm4, xmm3, xmm3
      4a:      	vaddss	xmm2, xmm2, xmm4
      4e:      	vmovsd	xmm4, qword ptr [rcx]
      52:      	vmulps	xmm5, xmm4, xmm4
      56:      	vaddss	xmm2, xmm2, xmm5
      5a:      	vmovshdup	xmm5, xmm5      # xmm5 = xmm5[1,1,3,3]
      5e:      	vaddss	xmm5, xmm2, xmm5
      62:      	vdivss	xmm2, xmm6, xmm5
      66:      	add	rcx, 0x10
      6a:      	dec	r8
      6d:      	jne	0x30 <mag_inverse_Quatf_dependent+0x30>
      6f:      	vbroadcastss	xmm0, dword ptr [rip] # 0x78 <mag_inverse_Quatf_dependent+0x78>
		0000000000000074:  IMAGE_REL_AMD64_REL32	__real@80000000
      78:      	vxorps	xmm1, xmm3, xmm0
      7c:      	vxorps	xmm0, xmm4, xmm0
      80:      	vdivss	xmm1, xmm1, xmm5
      84:      	vblendps	xmm0, xmm0, xmm4, 0x2   # xmm0 = xmm0[0],xmm4[1],xmm0[2,3]
      8a:      	vbroadcastss	xmm3, xmm5
      8f:      	vdivps	xmm0, xmm0, xmm3
      93:      	vinsertps	xmm1, xmm2, xmm1, 0x10 # xmm1 = xmm2[0],xmm1[0],xmm2[2,3]
      99:      	vmovlhps	xmm0, xmm1, xmm0        # xmm0 = xmm1[0],xmm0[0]
      9d:      	vmovups	xmmword ptr [rdx], xmm0
      a1:      	vmovaps	xmm6, xmmword ptr [rsp]
      a6:      	add	rsp, 0x18
      aa:      	ret
      ab:      	vmovaps	xmm0, xmmword ptr [rip] # 0xb3 <mag_inverse_Quatf_dependent+0xb3>
		00000000000000af:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      b3:      	vmovups	xmmword ptr [rdx], xmm0
      b7:      	vmovaps	xmm6, xmmword ptr [rsp]
      bc:      	add	rsp, 0x18
      c0:      	ret

0000000000000000 <dex_slerp_member_transition_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbp
       b:      	push	rbx
       c:      	sub	rsp, 0x218
      13:      	vmovaps	xmmword ptr [rsp + 0x200], xmm15
      1c:      	vmovaps	xmmword ptr [rsp + 0x1f0], xmm14
      25:      	vmovaps	xmmword ptr [rsp + 0x1e0], xmm13
      2e:      	vmovaps	xmmword ptr [rsp + 0x1d0], xmm12
      37:      	vmovaps	xmmword ptr [rsp + 0x1c0], xmm11
      40:      	vmovaps	xmmword ptr [rsp + 0x1b0], xmm10
      49:      	vmovaps	xmmword ptr [rsp + 0x1a0], xmm9
      52:      	vmovaps	xmmword ptr [rsp + 0x190], xmm8
      5b:      	vmovaps	xmmword ptr [rsp + 0x180], xmm7
      64:      	vmovaps	xmmword ptr [rsp + 0x170], xmm6
      6d:      	mov	qword ptr [rsp + 0x60], rdx
      72:      	mov	qword ptr [rsp + 0x68], r8
      77:      	test	r8, r8
      7a:      	je	0x49c <dex_slerp_member_transition_Quatf8_independent+0x49c>
      80:      	mov	rbx, rcx
      83:      	xor	r14d, r14d
      86:      	vbroadcastss	xmm9, dword ptr [rip] # 0x8f <dex_slerp_member_transition_Quatf8_independent+0x8f>
		000000000000008b:  IMAGE_REL_AMD64_REL32	__real@80000000
      8f:      	vmovss	xmm7, dword ptr [rip]   # 0x97 <dex_slerp_member_transition_Quatf8_independent+0x97>
		0000000000000093:  IMAGE_REL_AMD64_REL32	__real@bf800000
      97:      	vmovss	xmm10, dword ptr [rip]  # 0x9f <dex_slerp_member_transition_Quatf8_independent+0x9f>
		000000000000009b:  IMAGE_REL_AMD64_REL32	__real@3f800000
      9f:      	lea	r15, [rip]              # 0xa6 <dex_slerp_member_transition_Quatf8_independent+0xa6>
		00000000000000a2:  IMAGE_REL_AMD64_REL32	.rdata
      a6:      	mov	r12, qword ptr [rip]    # 0xad <dex_slerp_member_transition_Quatf8_independent+0xad>
		00000000000000a9:  IMAGE_REL_AMD64_REL32	__imp_acosf
      ad:      	mov	r13, qword ptr [rip]    # 0xb4 <dex_slerp_member_transition_Quatf8_independent+0xb4>
		00000000000000b0:  IMAGE_REL_AMD64_REL32	__imp_sinf
      b4:      	mov	rbp, qword ptr [rip]    # 0xbb <dex_slerp_member_transition_Quatf8_independent+0xbb>
		00000000000000b7:  IMAGE_REL_AMD64_REL32	__imp_cosf
      bb:      	jmp	0xf1 <dex_slerp_member_transition_Quatf8_independent+0xf1>
      bd:      	nop	dword ptr [rax]
      c0:      	mov	rax, r14
      c3:      	shl	rax, 0x7
      c7:      	mov	rcx, qword ptr [rsp + 0x60]
      cc:      	vmovaps	ymmword ptr [rcx + rax], ymm4
      d1:      	vmovaps	ymmword ptr [rcx + rax + 0x20], ymm2
      d7:      	vmovaps	ymmword ptr [rcx + rax + 0x40], ymm5
      dd:      	vmovaps	ymmword ptr [rcx + rax + 0x60], ymm0
      e3:      	inc	r14
      e6:      	cmp	r14, qword ptr [rsp + 0x68]
      eb:      	je	0x49c <dex_slerp_member_transition_Quatf8_independent+0x49c>
      f1:      	lea	rax, [r14 + 8*r14]
      f5:      	shl	rax, 0x5
      f9:      	lea	rsi, [rbx + rax]
      fd:      	vmovaps	ymm0, ymmword ptr [rbx + rax]
     102:      	vmovups	ymmword ptr [rsp + 0xf0], ymm0
     10b:      	vmovaps	ymm0, ymmword ptr [rbx + rax + 0xa0]
     114:      	vmovups	ymmword ptr [rsp + 0xd0], ymm0
     11d:      	vmovaps	ymm0, ymmword ptr [rbx + rax + 0xc0]
     126:      	vmovups	ymmword ptr [rsp + 0xb0], ymm0
     12f:      	vmovaps	ymm0, ymmword ptr [rbx + rax + 0xe0]
     138:      	vmovups	ymmword ptr [rsp + 0x90], ymm0
     141:      	vmovaps	ymm0, ymmword ptr [rbx + rax + 0x100]
     14a:      	vmovups	ymmword ptr [rsp + 0x70], ymm0
     150:      	vxorps	xmm4, xmm4, xmm4
     154:      	mov	rdi, -0x8
     15b:      	vxorps	xmm2, xmm2, xmm2
     15f:      	vxorps	xmm5, xmm5, xmm5
     163:      	vbroadcastss	ymm0, dword ptr [rip] # 0x16c <dex_slerp_member_transition_Quatf8_independent+0x16c>
		0000000000000168:  IMAGE_REL_AMD64_REL32	__real@3f800000
     16c:      	jmp	0x1d6 <dex_slerp_member_transition_Quatf8_independent+0x1d6>
     16e:      	vmovups	ymm3, ymmword ptr [rsp + 0x40]
     174:      	vblendps	ymm4, ymm3, ymm4, 0x10  # ymm4 = ymm3[0,1,2,3],ymm4[4],ymm3[5,6,7]
     17a:      	mov	eax, 0x4
     17f:      	nop
     180:      	vbroadcastss	ymm2, xmm2
     185:      	vmovd	xmm3, eax
     189:      	vpbroadcastd	ymm3, xmm3
     18e:      	vpcmpeqd	ymm3, ymm3, ymmword ptr [rip] # 0x196 <dex_slerp_member_transition_Quatf8_independent+0x196>
		0000000000000192:  IMAGE_REL_AMD64_REL32	__ymm@0000000700000006000000050000000400000003000000020000000100000000
     196:      	vmovups	ymm5, ymmword ptr [rsp + 0x150]
     19f:      	vblendvps	ymm2, ymm5, ymm2, ymm3
     1a5:      	vbroadcastss	ymm0, xmm0
     1aa:      	vmovups	ymm5, ymmword ptr [rsp + 0x130]
     1b3:      	vblendvps	ymm5, ymm5, ymm0, ymm3
     1b9:      	vbroadcastss	ymm0, xmm1
     1be:      	vmovups	ymm1, ymmword ptr [rsp + 0x110]
     1c7:      	vblendvps	ymm0, ymm1, ymm0, ymm3
     1cd:      	inc	rdi
     1d0:      	je	0xc0 <dex_slerp_member_transition_Quatf8_independent+0xc0>
     1d6:      	vmovups	ymmword ptr [rsp + 0x110], ymm0
     1df:      	vmovups	ymmword ptr [rsp + 0x130], ymm5
     1e8:      	vmovups	ymmword ptr [rsp + 0x150], ymm2
     1f1:      	vmovups	ymmword ptr [rsp + 0x40], ymm4
     1f7:      	vmovups	ymm0, ymmword ptr [rsp + 0xd0]
     200:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     206:      	vmovss	xmm11, dword ptr [rsp + 4*rdi + 0x40]
     20c:      	vmovups	ymm0, ymmword ptr [rsp + 0xb0]
     215:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     21b:      	vmovss	xmm13, dword ptr [rsp + 4*rdi + 0x40]
     221:      	vmovups	ymm0, ymmword ptr [rsp + 0x90]
     22a:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     230:      	vmovss	xmm14, dword ptr [rsp + 4*rdi + 0x40]
     236:      	vmovups	ymm0, ymmword ptr [rsp + 0x70]
     23c:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     242:      	vmovss	xmm15, dword ptr [rsp + 4*rdi + 0x40]
     248:      	vmovaps	ymm0, ymmword ptr [rsi + 0x20]
     24d:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     253:      	vmovss	xmm1, dword ptr [rsp + 4*rdi + 0x40]
     259:      	vmovaps	ymm0, ymmword ptr [rsi + 0x40]
     25e:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     264:      	vmovss	xmm2, dword ptr [rsp + 4*rdi + 0x40]
     26a:      	vmovaps	ymm0, ymmword ptr [rsi + 0x60]
     26f:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     275:      	vmovss	xmm3, dword ptr [rsp + 4*rdi + 0x40]
     27b:      	vmovaps	ymm0, ymmword ptr [rsi + 0x80]
     283:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     289:      	vmovss	xmm4, dword ptr [rsp + 4*rdi + 0x40]
     28f:      	vmovups	ymm0, ymmword ptr [rsp + 0xf0]
     298:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     29e:      	vmulss	xmm0, xmm11, xmm1
     2a2:      	vmulss	xmm5, xmm13, xmm2
     2a6:      	vaddss	xmm0, xmm0, xmm5
     2aa:      	vmulss	xmm5, xmm14, xmm3
     2ae:      	vaddss	xmm0, xmm0, xmm5
     2b2:      	vmulss	xmm5, xmm15, xmm4
     2b6:      	vaddss	xmm0, xmm0, xmm5
     2ba:      	vinsertps	xmm1, xmm1, xmm2, 0x10 # xmm1 = xmm1[0],xmm2[0],xmm1[2,3]
     2c0:      	vinsertps	xmm1, xmm1, xmm3, 0x20 # xmm1 = xmm1[0,1],xmm3[0],xmm1[3]
     2c6:      	vinsertps	xmm12, xmm1, xmm4, 0x30 # xmm12 = xmm1[0,1,2],xmm4[0]
     2cc:      	vxorps	xmm1, xmm9, xmm0
     2d0:      	vucomiss	xmm1, xmm0
     2d4:      	jbe	0x2db <dex_slerp_member_transition_Quatf8_independent+0x2db>
     2d6:      	vxorps	xmm12, xmm12, xmm9
     2db:      	vmovss	xmm8, dword ptr [rsp + 4*rdi + 0x40]
     2e1:      	vmaxss	xmm0, xmm1, xmm0
     2e5:      	vmaxss	xmm1, xmm7, xmm0
     2e9:      	vcmpltss	xmm0, xmm10, xmm0
     2ee:      	vbroadcastss	xmm2, dword ptr [rip] # 0x2f7 <dex_slerp_member_transition_Quatf8_independent+0x2f7>
		00000000000002f3:  IMAGE_REL_AMD64_REL32	__real@3f800000
     2f7:      	vblendvps	xmm6, xmm1, xmm2, xmm0
     2fd:      	vucomiss	xmm6, dword ptr [rip]   # 0x305 <dex_slerp_member_transition_Quatf8_independent+0x305>
		0000000000000301:  IMAGE_REL_AMD64_REL32	__real@3f7fdf3b
     305:      	jbe	0x330 <dex_slerp_member_transition_Quatf8_independent+0x330>
     307:      	vinsertps	xmm0, xmm11, xmm13, 0x10 # xmm0 = xmm11[0],xmm13[0],xmm11[2,3]
     30d:      	vinsertps	xmm0, xmm0, xmm14, 0x20 # xmm0 = xmm0[0,1],xmm14[0],xmm0[3]
     313:      	vinsertps	xmm0, xmm0, xmm15, 0x30 # xmm0 = xmm0[0,1,2],xmm15[0]
     319:      	vsubps	xmm1, xmm12, xmm0
     31d:      	vbroadcastss	xmm2, xmm8
     322:      	vmulps	xmm1, xmm1, xmm2
     326:      	vaddps	xmm0, xmm0, xmm1
     32a:      	jmp	0x3b0 <dex_slerp_member_transition_Quatf8_independent+0x3b0>
     32f:      	nop
     330:      	vmovaps	xmm0, xmm6
     334:      	vzeroupper
     337:      	call	r12
     33a:      	vmovaps	xmm7, xmm0
     33e:      	vmulss	xmm8, xmm8, xmm0
     342:      	vmovaps	xmm0, xmm8
     346:      	call	r13
     349:      	vmovaps	xmm10, xmm9
     34e:      	vmovaps	xmm9, xmm0
     352:      	vmovaps	xmm0, xmm7
     356:      	call	r13
     359:      	vmovaps	xmm7, xmm0
     35d:      	vmovaps	xmm0, xmm8
     361:      	call	rbp
     363:      	vmulss	xmm1, xmm9, xmm6
     367:      	vdivss	xmm1, xmm1, xmm7
     36b:      	vsubss	xmm0, xmm0, xmm1
     36f:      	vdivss	xmm1, xmm9, xmm7
     373:      	vmovaps	xmm9, xmm10
     378:      	vmovss	xmm10, dword ptr [rip]  # 0x380 <dex_slerp_member_transition_Quatf8_independent+0x380>
		000000000000037c:  IMAGE_REL_AMD64_REL32	__real@3f800000
     380:      	vmovss	xmm7, dword ptr [rip]   # 0x388 <dex_slerp_member_transition_Quatf8_independent+0x388>
		0000000000000384:  IMAGE_REL_AMD64_REL32	__real@bf800000
     388:      	vbroadcastss	xmm0, xmm0
     38d:      	vinsertps	xmm2, xmm11, xmm13, 0x10 # xmm2 = xmm11[0],xmm13[0],xmm11[2,3]
     393:      	vinsertps	xmm2, xmm2, xmm14, 0x20 # xmm2 = xmm2[0,1],xmm14[0],xmm2[3]
     399:      	vinsertps	xmm2, xmm2, xmm15, 0x30 # xmm2 = xmm2[0,1,2],xmm15[0]
     39f:      	vmulps	xmm0, xmm2, xmm0
     3a3:      	vbroadcastss	xmm1, xmm1
     3a8:      	vmulps	xmm1, xmm12, xmm1
     3ac:      	vaddps	xmm0, xmm1, xmm0
     3b0:      	vmulps	xmm1, xmm0, xmm0
     3b4:      	vshufpd	xmm2, xmm1, xmm1, 0x1   # xmm2 = xmm1[1,0]
     3b9:      	vaddps	xmm1, xmm1, xmm2
     3bd:      	vmovshdup	xmm2, xmm1      # xmm2 = xmm1[1,1,3,3]
     3c1:      	vaddss	xmm1, xmm1, xmm2
     3c5:      	vsqrtss	xmm1, xmm1, xmm1
     3c9:      	vaddss	xmm1, xmm1, dword ptr [rip] # 0x3d1 <dex_slerp_member_transition_Quatf8_independent+0x3d1>
		00000000000003cd:  IMAGE_REL_AMD64_REL32	__real@34000000
     3d1:      	vdivss	xmm1, xmm10, xmm1
     3d5:      	vbroadcastss	xmm1, xmm1
     3da:      	vmulps	xmm3, xmm0, xmm1
     3de:      	vmovshdup	xmm2, xmm3      # xmm2 = xmm3[1,1,3,3]
     3e2:      	vshufpd	xmm0, xmm3, xmm3, 0x1   # xmm0 = xmm3[1,0]
     3e7:      	vshufps	xmm1, xmm3, xmm3, 0xff  # xmm1 = xmm3[3,3,3,3]
     3ec:      	vbroadcastss	ymm4, xmm3
     3f1:      	lea	rax, [rdi + 0x8]
     3f5:      	cmp	eax, 0x6
     3f8:      	ja	0x444 <dex_slerp_member_transition_Quatf8_independent+0x444>
     3fa:      	mov	eax, eax
     3fc:      	movsxd	rax, dword ptr [r15 + 4*rax]
     400:      	add	rax, r15
     403:      	jmp	rax
     405:      	vmovups	ymm4, ymmword ptr [rsp + 0x40]
     40b:      	vblendps	ymm4, ymm4, ymm3, 0x1   # ymm4 = ymm3[0],ymm4[1,2,3,4,5,6,7]
     411:      	xor	eax, eax
     413:      	jmp	0x180 <dex_slerp_member_transition_Quatf8_independent+0x180>
     418:      	vmovups	ymm3, ymmword ptr [rsp + 0x40]
     41e:      	vblendps	ymm4, ymm3, ymm4, 0x4   # ymm4 = ymm3[0,1],ymm4[2],ymm3[3,4,5,6,7]
     424:      	mov	eax, 0x2
     429:      	jmp	0x180 <dex_slerp_member_transition_Quatf8_independent+0x180>
     42e:      	vmovups	ymm3, ymmword ptr [rsp + 0x40]
     434:      	vblendps	ymm4, ymm3, ymm4, 0x8   # ymm4 = ymm3[0,1,2],ymm4[3],ymm3[4,5,6,7]
     43a:      	mov	eax, 0x3
     43f:      	jmp	0x180 <dex_slerp_member_transition_Quatf8_independent+0x180>
     444:      	vmovups	ymm3, ymmword ptr [rsp + 0x40]
     44a:      	vblendps	ymm4, ymm3, ymm4, 0x80  # ymm4 = ymm3[0,1,2,3,4,5,6],ymm4[7]
     450:      	mov	eax, 0x7
     455:      	jmp	0x180 <dex_slerp_member_transition_Quatf8_independent+0x180>
     45a:      	vmovups	ymm3, ymmword ptr [rsp + 0x40]
     460:      	vblendps	ymm4, ymm3, ymm4, 0x2   # ymm4 = ymm3[0],ymm4[1],ymm3[2,3,4,5,6,7]
     466:      	mov	eax, 0x1
     46b:      	jmp	0x180 <dex_slerp_member_transition_Quatf8_independent+0x180>
     470:      	vmovups	ymm3, ymmword ptr [rsp + 0x40]
     476:      	vblendps	ymm4, ymm3, ymm4, 0x20  # ymm4 = ymm3[0,1,2,3,4],ymm4[5],ymm3[6,7]
     47c:      	mov	eax, 0x5
     481:      	jmp	0x180 <dex_slerp_member_transition_Quatf8_independent+0x180>
     486:      	vmovups	ymm3, ymmword ptr [rsp + 0x40]
     48c:      	vblendps	ymm4, ymm3, ymm4, 0x40  # ymm4 = ymm3[0,1,2,3,4,5],ymm4[6],ymm3[7]
     492:      	mov	eax, 0x6
     497:      	jmp	0x180 <dex_slerp_member_transition_Quatf8_independent+0x180>
     49c:      	vmovaps	xmm6, xmmword ptr [rsp + 0x170]
     4a5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x180]
     4ae:      	vmovaps	xmm8, xmmword ptr [rsp + 0x190]
     4b7:      	vmovaps	xmm9, xmmword ptr [rsp + 0x1a0]
     4c0:      	vmovaps	xmm10, xmmword ptr [rsp + 0x1b0]
     4c9:      	vmovaps	xmm11, xmmword ptr [rsp + 0x1c0]
     4d2:      	vmovaps	xmm12, xmmword ptr [rsp + 0x1d0]
     4db:      	vmovaps	xmm13, xmmword ptr [rsp + 0x1e0]
     4e4:      	vmovaps	xmm14, xmmword ptr [rsp + 0x1f0]
     4ed:      	vmovaps	xmm15, xmmword ptr [rsp + 0x200]
     4f6:      	add	rsp, 0x218
     4fd:      	pop	rbx
     4fe:      	pop	rbp
     4ff:      	pop	rdi
     500:      	pop	rsi
     501:      	pop	r12
     503:      	pop	r13
     505:      	pop	r14
     507:      	pop	r15
     509:      	vzeroupper
     50c:      	ret

0000000000000000 <mag_slerp_member_transition_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbx
       b:      	sub	rsp, 0xb0
      12:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm14
      1b:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      24:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      2d:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      33:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      39:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      3f:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      45:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      4b:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      51:      	test	r8, r8
      54:      	je	0x19b <mag_slerp_member_transition_Quatf8_independent+0x19b>
      5a:      	mov	rsi, r8
      5d:      	mov	rdi, rdx
      60:      	mov	rbx, rcx
      63:      	xor	r14d, r14d
      66:      	vxorps	xmm8, xmm8, xmm8
      6b:      	vbroadcastss	xmm9, dword ptr [rip] # 0x74 <mag_slerp_member_transition_Quatf8_independent+0x74>
		0000000000000070:  IMAGE_REL_AMD64_REL32	__real@80000000
      74:      	vbroadcastss	xmm10, dword ptr [rip] # 0x7d <mag_slerp_member_transition_Quatf8_independent+0x7d>
		0000000000000079:  IMAGE_REL_AMD64_REL32	__real@7fffffff
      7d:      	vmovss	xmm11, dword ptr [rip]  # 0x85 <mag_slerp_member_transition_Quatf8_independent+0x85>
		0000000000000081:  IMAGE_REL_AMD64_REL32	__real@3f7fff58
      85:      	mov	r15, qword ptr [rip]    # 0x8c <mag_slerp_member_transition_Quatf8_independent+0x8c>
		0000000000000088:  IMAGE_REL_AMD64_REL32	__imp_acosf
      8c:      	vmovss	xmm12, dword ptr [rip]  # 0x94 <mag_slerp_member_transition_Quatf8_independent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__real@3f800000
      94:      	mov	r12, qword ptr [rip]    # 0x9b <mag_slerp_member_transition_Quatf8_independent+0x9b>
		0000000000000097:  IMAGE_REL_AMD64_REL32	__imp_sinf
      9b:      	jmp	0xb7 <mag_slerp_member_transition_Quatf8_independent+0xb7>
      9d:      	nop	dword ptr [rax]
      a0:      	inc	r14
      a3:      	add	rbx, 0x120
      aa:      	sub	rdi, -0x80
      ae:      	cmp	r14, rsi
      b1:      	je	0x19b <mag_slerp_member_transition_Quatf8_independent+0x19b>
      b7:      	mov	r13d, 0x8
      bd:      	jmp	0x117 <mag_slerp_member_transition_Quatf8_independent+0x117>
      bf:      	nop
      c0:      	call	r15
      c3:      	vmovaps	xmm6, xmm0
      c7:      	vsubss	xmm0, xmm12, xmm14
      cc:      	vmulss	xmm0, xmm0, xmm6
      d0:      	call	r12
      d3:      	vmovaps	xmm7, xmm0
      d7:      	vmulss	xmm0, xmm14, xmm6
      db:      	call	r12
      de:      	vbroadcastss	xmm1, xmm7
      e3:      	vmulps	xmm1, xmm13, xmm1
      e7:      	vbroadcastss	xmm0, xmm0
      ec:      	vmulps	xmm0, xmm0, xmmword ptr [rbx + 4*r13]
      f2:      	vaddps	xmm7, xmm1, xmm0
      f6:      	vmovaps	xmm0, xmm6
      fa:      	call	r12
      fd:      	vbroadcastss	xmm0, xmm0
     102:      	vdivps	xmm0, xmm7, xmm0
     106:      	vmovups	xmmword ptr [rdi + 4*r13 - 0x20], xmm0
     10d:      	add	r13, 0x4
     111:      	cmp	r13, 0x28
     115:      	je	0xa0 <mag_slerp_member_transition_Quatf8_independent+0xa0>
     117:      	vmovups	xmm1, xmmword ptr [rbx + 4*r13]
     11d:      	vmovups	xmm13, xmmword ptr [rbx + 4*r13 + 0x80]
     127:      	vmulps	xmm0, xmm13, xmm1
     12b:      	vaddss	xmm2, xmm8, xmm0
     12f:      	vmovshdup	xmm3, xmm0      # xmm3 = xmm0[1,1,3,3]
     133:      	vaddss	xmm2, xmm2, xmm3
     137:      	vshufpd	xmm3, xmm0, xmm0, 0x1   # xmm3 = xmm0[1,0]
     13c:      	vaddss	xmm2, xmm2, xmm3
     140:      	vshufps	xmm0, xmm0, xmm0, 0xff  # xmm0 = xmm0[3,3,3,3]
     145:      	vaddss	xmm0, xmm2, xmm0
     149:      	vucomiss	xmm8, xmm0
     14d:      	jbe	0x154 <mag_slerp_member_transition_Quatf8_independent+0x154>
     14f:      	vxorps	xmm13, xmm13, xmm9
     154:      	vmovss	xmm14, dword ptr [rbx + r13 - 0x8]
     15b:      	vandps	xmm0, xmm10, xmm0
     15f:      	vucomiss	xmm0, xmm11
     164:      	jb	0xc0 <mag_slerp_member_transition_Quatf8_independent+0xc0>
     16a:      	vsubss	xmm0, xmm12, xmm14
     16f:      	vbroadcastss	xmm0, xmm0
     174:      	vmulps	xmm0, xmm13, xmm0
     178:      	vbroadcastss	xmm2, xmm14
     17d:      	vmulps	xmm1, xmm2, xmm1
     181:      	vaddps	xmm0, xmm1, xmm0
     185:      	vmovups	xmmword ptr [rdi + 4*r13 - 0x20], xmm0
     18c:      	add	r13, 0x4
     190:      	cmp	r13, 0x28
     194:      	jne	0x117 <mag_slerp_member_transition_Quatf8_independent+0x117>
     196:      	jmp	0xa0 <mag_slerp_member_transition_Quatf8_independent+0xa0>
     19b:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     1a1:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     1a7:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     1ad:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     1b3:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     1b9:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     1bf:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     1c8:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     1d1:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     1da:      	add	rsp, 0xb0
     1e1:      	pop	rbx
     1e2:      	pop	rdi
     1e3:      	pop	rsi
     1e4:      	pop	r12
     1e6:      	pop	r13
     1e8:      	pop	r14
     1ea:      	pop	r15
     1ec:      	ret

0000000000000000 <dex_ctor_copy_Quatf4_independent>:
       0:      	sub	rsp, 0x48
       4:      	test	r8, r8
       7:      	je	0x6f <dex_ctor_copy_Quatf4_independent+0x6f>
       9:      	lea	rax, [rsp + 0x10]
       e:      	add	rcx, 0x30
      12:      	xor	r9d, r9d
      15:      	nop	word ptr cs:[rax + rax]
      20:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x30]
      27:      	vmovaps	xmmword ptr [rsp], xmm0
      2c:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x20]
      33:      	vmovaps	xmmword ptr [rax], xmm0
      37:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x10]
      3e:      	vmovaps	xmmword ptr [rax + 0x10], xmm0
      43:      	vmovaps	xmm0, xmmword ptr [rcx + r9]
      49:      	vmovaps	xmmword ptr [rax + 0x20], xmm0
      4e:      	vmovups	ymm0, ymmword ptr [rsp]
      53:      	vmovups	ymm1, ymmword ptr [rsp + 0x20]
      59:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm1
      60:      	vmovups	ymmword ptr [rdx + r9], ymm0
      66:      	add	r9, 0x40
      6a:      	dec	r8
      6d:      	jne	0x20 <dex_ctor_copy_Quatf4_independent+0x20>
      6f:      	add	rsp, 0x48
      73:      	vzeroupper
      76:      	ret

0000000000000000 <mag_ctor_copy_Quatf4_independent>:
       0:      	test	r8, r8
       3:      	je	0xe3 <mag_ctor_copy_Quatf4_independent+0xe3>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <mag_ctor_copy_Quatf4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0xab <mag_ctor_copy_Quatf4_independent+0xab>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x70
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x70]
      37:      	vmovups	xmmword ptr [rdx + r10 - 0x70], xmm0
      3e:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x60]
      45:      	vmovups	xmmword ptr [rdx + r10 - 0x60], xmm0
      4c:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x50]
      53:      	vmovups	xmmword ptr [rdx + r10 - 0x50], xmm0
      5a:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x40]
      61:      	vmovups	xmmword ptr [rdx + r10 - 0x40], xmm0
      68:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x30]
      6f:      	vmovups	xmmword ptr [rdx + r10 - 0x30], xmm0
      76:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x20]
      7d:      	vmovups	xmmword ptr [rdx + r10 - 0x20], xmm0
      84:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x10]
      8b:      	vmovups	xmmword ptr [rdx + r10 - 0x10], xmm0
      92:      	vmovups	xmm0, xmmword ptr [rcx + r10]
      98:      	vmovups	xmmword ptr [rdx + r10], xmm0
      9e:      	add	rax, 0x2
      a2:      	sub	r10, -0x80
      a6:      	cmp	r9, rax
      a9:      	jne	0x30 <mag_ctor_copy_Quatf4_independent+0x30>
      ab:      	test	r8b, 0x1
      af:      	je	0xe3 <mag_ctor_copy_Quatf4_independent+0xe3>
      b1:      	shl	rax, 0x6
      b5:      	vmovups	xmm0, xmmword ptr [rcx + rax]
      ba:      	vmovups	xmmword ptr [rdx + rax], xmm0
      bf:      	vmovups	xmm0, xmmword ptr [rcx + rax + 0x10]
      c5:      	vmovups	xmmword ptr [rdx + rax + 0x10], xmm0
      cb:      	vmovups	xmm0, xmmword ptr [rcx + rax + 0x20]
      d1:      	vmovups	xmmword ptr [rdx + rax + 0x20], xmm0
      d7:      	vmovups	xmm0, xmmword ptr [rcx + rax + 0x30]
      dd:      	vmovups	xmmword ptr [rdx + rax + 0x30], xmm0
      e3:      	ret

0000000000000000 <dex_general_rotate_Quatd2_independent>:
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
      4b:      	je	0x1b2 <dex_general_rotate_Quatd2_independent+0x1b2>
      51:      	add	rcx, 0x70
      55:      	add	rdx, 0x20
      59:      	vxorpd	xmm0, xmm0, xmm0
      5d:      	nop	dword ptr [rax]
      60:      	vmovapd	xmm2, xmmword ptr [rcx - 0x10]
      65:      	vmovapd	xmm7, xmmword ptr [rcx - 0x70]
      6a:      	vmovapd	xmm8, xmmword ptr [rcx - 0x60]
      6f:      	vmovapd	xmm9, xmmword ptr [rcx - 0x50]
      74:      	vmovapd	xmm4, xmmword ptr [rcx - 0x30]
      79:      	vmulpd	xmm6, xmm8, xmm2
      7d:      	vmovapd	xmm5, xmmword ptr [rcx - 0x20]
      82:      	vmulpd	xmm10, xmm9, xmm5
      86:      	vmulpd	xmm11, xmm4, xmm0
      8a:      	vmovapd	xmm3, xmmword ptr [rcx]
      8e:      	vmulpd	xmm12, xmm7, xmm3
      92:      	vmulpd	xmm13, xmm7, xmm2
      96:      	vmulpd	xmm14, xmm5, xmm0
      9a:      	vmulpd	xmm15, xmm9, xmm4
      9e:      	vmulpd	xmm1, xmm8, xmm3
      a2:      	vaddpd	xmm11, xmm11, xmm12
      a7:      	vsubpd	xmm1, xmm1, xmm15
      ac:      	vmulpd	xmm12, xmm2, xmm0
      b0:      	vmulpd	xmm15, xmm8, xmm4
      b4:      	vaddpd	xmm10, xmm10, xmm11
      b9:      	vmulpd	xmm11, xmm9, xmm3
      bd:      	vaddpd	xmm11, xmm15, xmm11
      c2:      	vmulpd	xmm15, xmm7, xmm5
      c6:      	vaddpd	xmm1, xmm14, xmm1
      ca:      	vmulpd	xmm9, xmm9, xmm2
      ce:      	vmulpd	xmm8, xmm8, xmm5
      d2:      	vmulpd	xmm7, xmm7, xmm4
      d6:      	vsubpd	xmm11, xmm11, xmm15
      db:      	vmulpd	xmm14, xmm3, xmm0
      df:      	vsubpd	xmm7, xmm14, xmm7
      e3:      	vsubpd	xmm7, xmm7, xmm8
      e8:      	vsubpd	xmm6, xmm10, xmm6
      ec:      	vmovddup	xmm14, qword ptr [rip]  # xmm14 = mem[0,0]
                                                # 0xf4 <dex_general_rotate_Quatd2_independent+0xf4>
		00000000000000f0:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      f4:      	vxorpd	xmm8, xmm14, xmm2
      f8:      	vxorpd	xmm10, xmm14, xmm5
      fc:      	vxorpd	xmm14, xmm14, xmm4
     100:      	vaddpd	xmm1, xmm13, xmm1
     104:      	vmulpd	xmm4, xmm4, xmm4
     108:      	vmulpd	xmm5, xmm5, xmm5
     10c:      	vaddpd	xmm4, xmm5, xmm4
     110:      	vaddpd	xmm5, xmm12, xmm11
     115:      	vmulpd	xmm2, xmm2, xmm2
     119:      	vaddpd	xmm2, xmm2, xmm4
     11d:      	vmulpd	xmm4, xmm3, xmm3
     121:      	vsubpd	xmm7, xmm7, xmm9
     126:      	vaddpd	xmm2, xmm4, xmm2
     12a:      	vdivpd	xmm4, xmm14, xmm2
     12e:      	vdivpd	xmm9, xmm10, xmm2
     132:      	vdivpd	xmm8, xmm8, xmm2
     136:      	vdivpd	xmm2, xmm3, xmm2
     13a:      	vmulpd	xmm3, xmm9, xmm5
     13e:      	vmulpd	xmm10, xmm8, xmm1
     142:      	vmulpd	xmm11, xmm6, xmm2
     146:      	vmulpd	xmm12, xmm7, xmm4
     14a:      	vmulpd	xmm13, xmm5, xmm4
     14e:      	vmulpd	xmm14, xmm8, xmm6
     152:      	vaddpd	xmm11, xmm12, xmm11
     157:      	vmulpd	xmm12, xmm9, xmm7
     15b:      	vsubpd	xmm12, xmm12, xmm14
     160:      	vmulpd	xmm14, xmm1, xmm2
     164:      	vaddpd	xmm10, xmm10, xmm11
     169:      	vaddpd	xmm11, xmm14, xmm12
     16e:      	vmulpd	xmm2, xmm5, xmm2
     172:      	vmulpd	xmm1, xmm1, xmm4
     176:      	vsubpd	xmm3, xmm10, xmm3
     17a:      	vmulpd	xmm4, xmm9, xmm6
     17e:      	vmulpd	xmm5, xmm8, xmm7
     182:      	vaddpd	xmm4, xmm5, xmm4
     186:      	vaddpd	xmm5, xmm13, xmm11
     18b:      	vsubpd	xmm1, xmm4, xmm1
     18f:      	vaddpd	xmm1, xmm2, xmm1
     193:      	vmovapd	xmmword ptr [rdx - 0x20], xmm3
     198:      	vmovapd	xmmword ptr [rdx - 0x10], xmm5
     19d:      	vmovapd	xmmword ptr [rdx], xmm1
     1a1:      	sub	rcx, -0x80
     1a5:      	add	rdx, 0x30
     1a9:      	dec	r8
     1ac:      	jne	0x60 <dex_general_rotate_Quatd2_independent+0x60>
     1b2:      	vmovaps	xmm6, xmmword ptr [rsp]
     1b7:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     1bd:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     1c3:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     1c9:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     1cf:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     1d5:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     1db:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     1e1:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     1ea:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     1f3:      	add	rsp, 0xa8
     1fa:      	ret

0000000000000000 <mag_general_rotate_Quatd2_independent>:
       0:      	sub	rsp, 0x208
       7:      	vmovapd	xmmword ptr [rsp + 0x1f0], xmm15
      10:      	vmovapd	xmmword ptr [rsp + 0x1e0], xmm14
      19:      	vmovapd	xmmword ptr [rsp + 0x1d0], xmm13
      22:      	vmovapd	xmmword ptr [rsp + 0x1c0], xmm12
      2b:      	vmovapd	xmmword ptr [rsp + 0x1b0], xmm11
      34:      	vmovapd	xmmword ptr [rsp + 0x1a0], xmm10
      3d:      	vmovapd	xmmword ptr [rsp + 0x190], xmm9
      46:      	vmovapd	xmmword ptr [rsp + 0x180], xmm8
      4f:      	vmovapd	xmmword ptr [rsp + 0x170], xmm7
      58:      	vmovapd	xmmword ptr [rsp + 0x160], xmm6
      61:      	test	r8, r8
      64:      	je	0x366 <mag_general_rotate_Quatd2_independent+0x366>
      6a:      	cmp	r8, 0x4
      6e:      	jb	0x97 <mag_general_rotate_Quatd2_independent+0x97>
      70:      	mov	rax, r8
      73:      	shl	rax, 0x7
      77:      	add	rax, rcx
      7a:      	cmp	rdx, rax
      7d:      	jae	0x3cb <mag_general_rotate_Quatd2_independent+0x3cb>
      83:      	lea	rax, [r8 + 2*r8]
      87:      	shl	rax, 0x4
      8b:      	add	rax, rdx
      8e:      	cmp	rcx, rax
      91:      	jae	0x3cb <mag_general_rotate_Quatd2_independent+0x3cb>
      97:      	xor	eax, eax
      99:      	mov	r9, rax
      9c:      	shl	r9, 0x7
      a0:      	add	rcx, r9
      a3:      	add	rcx, 0x78
      a7:      	lea	r9, [rax + 2*rax]
      ab:      	shl	r9, 0x4
      af:      	add	rdx, r9
      b2:      	add	rdx, 0x28
      b6:      	sub	r8, rax
      b9:      	vxorpd	xmm0, xmm0, xmm0
      bd:      	vmovddup	xmm1, qword ptr [rip]   # xmm1 = mem[0,0]
                                                # 0xc5 <mag_general_rotate_Quatd2_independent+0xc5>
		00000000000000c1:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      c5:      	vxorpd	xmm2, xmm2, xmm2
      c9:      	nop	dword ptr [rax]
      d0:      	vmovsd	xmm4, qword ptr [rcx - 0x68]
      d5:      	vmovddup	xmm3, qword ptr [rcx - 0x20] # xmm3 = mem[0,0]
      da:      	vmulsd	xmm7, xmm4, xmm3
      de:      	vmovsd	xmm8, qword ptr [rcx - 0x28]
      e3:      	vmulsd	xmm9, xmm8, xmm0
      e7:      	vmulsd	xmm5, xmm3, xmm0
      eb:      	vmulsd	xmm6, xmm8, xmm4
      ef:      	vmovupd	xmm10, xmmword ptr [rcx - 0x78]
      f4:      	vmulpd	xmm11, xmm10, xmm3
      f8:      	vmovupd	xmm12, xmmword ptr [rcx - 0x38]
      fd:      	vmulpd	xmm13, xmm12, xmm2
     101:      	vmovddup	xmm14, qword ptr [rcx - 0x78] # xmm14 = mem[0,0]
     106:      	vaddsd	xmm7, xmm9, xmm7
     10a:      	vblendpd	xmm9, xmm14, xmm4, 0x1  # xmm9 = xmm4[0],xmm14[1]
     110:      	vmovupd	xmm14, xmmword ptr [rcx - 0x30]
     115:      	vmulpd	xmm9, xmm9, xmm14
     11a:      	vaddpd	xmm11, xmm11, xmm13
     11f:      	vshufpd	xmm4, xmm10, xmm4, 0x1  # xmm4 = xmm10[1],xmm4[0]
     124:      	vshufpd	xmm13, xmm14, xmm12, 0x1 # xmm13 = xmm14[1],xmm12[0]
     12a:      	vmulpd	xmm4, xmm13, xmm4
     12e:      	vsubpd	xmm4, xmm9, xmm4
     132:      	vmovsd	xmm9, qword ptr [rcx - 0x70]
     137:      	vmulsd	xmm13, xmm9, xmm12
     13c:      	vmovsd	xmm14, qword ptr [rcx - 0x30]
     141:      	vaddpd	xmm4, xmm11, xmm4
     145:      	vmulsd	xmm11, xmm10, xmm14
     14a:      	vsubsd	xmm11, xmm13, xmm11
     14f:      	vxorpd	xmm13, xmm8, xmm1
     153:      	vmulsd	xmm8, xmm8, xmm8
     158:      	vaddsd	xmm7, xmm11, xmm7
     15c:      	vmulsd	xmm11, xmm3, xmm3
     160:      	vmulsd	xmm10, xmm10, xmm12
     165:      	vaddsd	xmm10, xmm10, xmm0
     169:      	vmulsd	xmm9, xmm9, xmm14
     16e:      	vaddsd	xmm9, xmm10, xmm9
     173:      	vxorpd	xmm10, xmm12, xmm1
     177:      	vaddsd	xmm6, xmm9, xmm6
     17b:      	vmulsd	xmm9, xmm12, xmm12
     180:      	vmulsd	xmm12, xmm14, xmm14
     185:      	vaddsd	xmm9, xmm9, xmm12
     18a:      	vsubsd	xmm5, xmm5, xmm6
     18e:      	vaddsd	xmm6, xmm9, xmm8
     193:      	vaddsd	xmm6, xmm11, xmm6
     197:      	vmovddup	xmm8, xmm6              # xmm8 = xmm6[0,0]
     19b:      	vdivpd	xmm8, xmm10, xmm8
     1a0:      	vdivsd	xmm9, xmm13, xmm6
     1a4:      	vdivsd	xmm3, xmm3, xmm6
     1a8:      	vmovddup	xmm6, xmm5              # xmm6 = xmm5[0,0]
     1ac:      	vmulpd	xmm6, xmm8, xmm6
     1b0:      	vmulsd	xmm5, xmm9, xmm5
     1b4:      	vmovddup	xmm10, xmm3             # xmm10 = xmm3[0,0]
     1b8:      	vmulsd	xmm3, xmm7, xmm3
     1bc:      	vmulpd	xmm10, xmm10, xmm4
     1c0:      	vshufpd	xmm11, xmm4, xmm4, 0x1  # xmm11 = xmm4[1,0]
     1c5:      	vshufpd	xmm12, xmm4, xmm7, 0x1  # xmm12 = xmm4[1],xmm7[0]
     1ca:      	vunpcklpd	xmm13, xmm9, xmm8 # xmm13 = xmm9[0],xmm8[0]
     1cf:      	vaddsd	xmm3, xmm5, xmm3
     1d3:      	vmulpd	xmm5, xmm12, xmm13
     1d8:      	vunpcklpd	xmm7, xmm7, xmm4 # xmm7 = xmm7[0],xmm4[0]
     1dc:      	vshufpd	xmm9, xmm8, xmm9, 0x1   # xmm9 = xmm8[1],xmm9[0]
     1e2:      	vaddpd	xmm6, xmm10, xmm6
     1e6:      	vmulpd	xmm7, xmm9, xmm7
     1ea:      	vsubpd	xmm5, xmm5, xmm7
     1ee:      	vmulsd	xmm7, xmm11, xmm8
     1f3:      	vaddpd	xmm5, xmm6, xmm5
     1f7:      	vshufpd	xmm6, xmm8, xmm8, 0x1   # xmm6 = xmm8[1,0]
     1fd:      	vmulsd	xmm4, xmm4, xmm6
     201:      	vsubsd	xmm4, xmm4, xmm7
     205:      	vaddsd	xmm3, xmm4, xmm3
     209:      	vmovupd	xmmword ptr [rdx - 0x28], xmm5
     20e:      	vmovsd	qword ptr [rdx - 0x18], xmm3
     213:      	vmovsd	xmm7, qword ptr [rcx - 0x48]
     218:      	vmovddup	xmm3, qword ptr [rcx]   # xmm3 = mem[0,0]
     21c:      	vmulsd	xmm5, xmm7, xmm3
     220:      	vmovsd	xmm4, qword ptr [rcx - 0x8]
     225:      	vmovupd	xmm9, xmmword ptr [rcx - 0x58]
     22a:      	vmulsd	xmm6, xmm4, xmm0
     22e:      	vmulpd	xmm10, xmm9, xmm3
     232:      	vmovupd	xmm8, xmmword ptr [rcx - 0x18]
     237:      	vmovddup	xmm11, qword ptr [rcx - 0x58] # xmm11 = mem[0,0]
     23c:      	vmulpd	xmm12, xmm8, xmm2
     240:      	vblendpd	xmm11, xmm11, xmm7, 0x1 # xmm11 = xmm7[0],xmm11[1]
     246:      	vmovupd	xmm13, xmmword ptr [rcx - 0x10]
     24b:      	vmulpd	xmm11, xmm11, xmm13
     250:      	vaddsd	xmm5, xmm5, xmm6
     254:      	vshufpd	xmm6, xmm9, xmm7, 0x1   # xmm6 = xmm9[1],xmm7[0]
     259:      	vshufpd	xmm13, xmm13, xmm8, 0x1 # xmm13 = xmm13[1],xmm8[0]
     25f:      	vmulpd	xmm6, xmm13, xmm6
     263:      	vaddpd	xmm10, xmm10, xmm12
     268:      	vmovsd	xmm12, qword ptr [rcx - 0x50]
     26d:      	vmulsd	xmm13, xmm12, xmm8
     272:      	vmovsd	xmm14, qword ptr [rcx - 0x10]
     277:      	vsubpd	xmm11, xmm11, xmm6
     27b:      	vmulsd	xmm6, xmm9, xmm14
     280:      	vsubsd	xmm6, xmm13, xmm6
     284:      	vaddsd	xmm6, xmm6, xmm5
     288:      	vmulsd	xmm5, xmm9, xmm8
     28d:      	vaddsd	xmm5, xmm5, xmm0
     291:      	vmulsd	xmm9, xmm12, xmm14
     296:      	vaddsd	xmm9, xmm9, xmm5
     29a:      	vaddpd	xmm5, xmm10, xmm11
     29f:      	vmulsd	xmm10, xmm3, xmm0
     2a3:      	vmulsd	xmm7, xmm7, xmm4
     2a7:      	vaddsd	xmm7, xmm9, xmm7
     2ab:      	vmulsd	xmm9, xmm8, xmm8
     2b0:      	vmulsd	xmm11, xmm14, xmm14
     2b5:      	vaddsd	xmm9, xmm9, xmm11
     2ba:      	vmulsd	xmm11, xmm4, xmm4
     2be:      	vxorpd	xmm4, xmm4, xmm1
     2c2:      	vaddsd	xmm9, xmm9, xmm11
     2c7:      	vmulsd	xmm11, xmm3, xmm3
     2cb:      	vxorpd	xmm8, xmm8, xmm1
     2cf:      	vsubsd	xmm7, xmm10, xmm7
     2d3:      	vaddsd	xmm9, xmm11, xmm9
     2d8:      	vmovddup	xmm10, xmm9             # xmm10 = xmm9[0,0]
     2dd:      	vdivsd	xmm4, xmm4, xmm9
     2e2:      	vdivpd	xmm8, xmm8, xmm10
     2e7:      	vdivsd	xmm3, xmm3, xmm9
     2ec:      	vmulsd	xmm9, xmm7, xmm4
     2f0:      	vmulsd	xmm10, xmm6, xmm3
     2f4:      	vaddsd	xmm9, xmm9, xmm10
     2f9:      	vshufpd	xmm10, xmm5, xmm6, 0x1  # xmm10 = xmm5[1],xmm6[0]
     2fe:      	vunpcklpd	xmm11, xmm4, xmm8 # xmm11 = xmm4[0],xmm8[0]
     303:      	vmulpd	xmm10, xmm10, xmm11
     308:      	vmovddup	xmm7, xmm7              # xmm7 = xmm7[0,0]
     30c:      	vmulpd	xmm7, xmm8, xmm7
     310:      	vmovddup	xmm3, xmm3              # xmm3 = xmm3[0,0]
     314:      	vmulpd	xmm3, xmm5, xmm3
     318:      	vaddpd	xmm3, xmm7, xmm3
     31c:      	vunpcklpd	xmm6, xmm6, xmm5 # xmm6 = xmm6[0],xmm5[0]
     320:      	vshufpd	xmm4, xmm8, xmm4, 0x1   # xmm4 = xmm8[1],xmm4[0]
     325:      	vmulpd	xmm4, xmm6, xmm4
     329:      	vsubpd	xmm4, xmm10, xmm4
     32d:      	vaddpd	xmm3, xmm3, xmm4
     331:      	vshufpd	xmm4, xmm5, xmm5, 0x1   # xmm4 = xmm5[1,0]
     336:      	vmulsd	xmm4, xmm8, xmm4
     33a:      	vshufpd	xmm6, xmm8, xmm8, 0x1   # xmm6 = xmm8[1,0]
     340:      	vmulsd	xmm5, xmm5, xmm6
     344:      	vsubsd	xmm4, xmm5, xmm4
     348:      	vaddsd	xmm4, xmm9, xmm4
     34c:      	vmovupd	xmmword ptr [rdx - 0x10], xmm3
     351:      	vmovsd	qword ptr [rdx], xmm4
     355:      	sub	rcx, -0x80
     359:      	add	rdx, 0x30
     35d:      	dec	r8
     360:      	jne	0xd0 <mag_general_rotate_Quatd2_independent+0xd0>
     366:      	vmovaps	xmm6, xmmword ptr [rsp + 0x160]
     36f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x170]
     378:      	vmovaps	xmm8, xmmword ptr [rsp + 0x180]
     381:      	vmovaps	xmm9, xmmword ptr [rsp + 0x190]
     38a:      	vmovaps	xmm10, xmmword ptr [rsp + 0x1a0]
     393:      	vmovaps	xmm11, xmmword ptr [rsp + 0x1b0]
     39c:      	vmovaps	xmm12, xmmword ptr [rsp + 0x1c0]
     3a5:      	vmovaps	xmm13, xmmword ptr [rsp + 0x1d0]
     3ae:      	vmovaps	xmm14, xmmword ptr [rsp + 0x1e0]
     3b7:      	vmovaps	xmm15, xmmword ptr [rsp + 0x1f0]
     3c0:      	add	rsp, 0x208
     3c7:      	vzeroupper
     3ca:      	ret
     3cb:      	mov	rax, r8
     3ce:      	and	rax, -0x4
     3d2:      	lea	r9, [rcx + 0x1f8]
     3d9:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x3e2 <mag_general_rotate_Quatd2_independent+0x3e2>
		00000000000003de:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
     3e2:      	vmovupd	ymmword ptr [rsp + 0x80], ymm0
     3eb:      	mov	r10, rax
     3ee:      	mov	r11, rdx
     3f1:      	nop	word ptr cs:[rax + rax]
     400:      	vmovsd	xmm0, qword ptr [r9 - 0xf8]
     409:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x78] # xmm0 = xmm0[0],mem[0]
     40f:      	vmovsd	xmm1, qword ptr [r9 - 0x1f8]
     418:      	vmovhpd	xmm2, xmm1, qword ptr [r9 - 0x178] # xmm2 = xmm1[0],mem[0]
     421:      	vmovsd	xmm1, qword ptr [r9 - 0x1f0]
     42a:      	vmovsd	xmm3, qword ptr [r9 - 0xf0]
     433:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0x70] # xmm3 = xmm3[0],mem[0]
     439:      	vmovsd	xmm4, qword ptr [r9 - 0x1e8]
     442:      	vmovhpd	xmm5, xmm1, qword ptr [r9 - 0x170] # xmm5 = xmm1[0],mem[0]
     44b:      	vmovsd	xmm1, qword ptr [r9 - 0xe8]
     454:      	vmovhpd	xmm7, xmm1, qword ptr [r9 - 0x68] # xmm7 = xmm1[0],mem[0]
     45a:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x168] # xmm4 = xmm4[0],mem[0]
     463:      	vmovsd	xmm1, qword ptr [r9 - 0x1d8]
     46c:      	vmovsd	xmm6, qword ptr [r9 - 0xa0]
     475:      	vmovhpd	xmm8, xmm6, qword ptr [r9 - 0x20] # xmm8 = xmm6[0],mem[0]
     47b:      	vmovsd	xmm6, qword ptr [r9 - 0x1a0]
     484:      	vmovhpd	xmm11, xmm6, qword ptr [r9 - 0x120] # xmm11 = xmm6[0],mem[0]
     48d:      	vinsertf128	ymm6, ymm2, xmm0, 0x1
     493:      	vmovsd	xmm0, qword ptr [r9 - 0xb8]
     49c:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x38] # xmm0 = xmm0[0],mem[0]
     4a2:      	vinsertf128	ymm10, ymm5, xmm3, 0x1
     4a8:      	vmovsd	xmm2, qword ptr [r9 - 0x1b8]
     4b1:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x138] # xmm2 = xmm2[0],mem[0]
     4ba:      	vinsertf128	ymm9, ymm4, xmm7, 0x1
     4c0:      	vinsertf128	ymm5, ymm11, xmm8, 0x1
     4c6:      	vmovupd	ymmword ptr [rsp + 0x40], ymm5
     4cc:      	vinsertf128	ymm4, ymm2, xmm0, 0x1
     4d2:      	vmovsd	xmm0, qword ptr [r9 - 0xb0]
     4db:      	vmulpd	ymm2, ymm6, ymm5
     4df:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x30] # xmm0 = xmm0[0],mem[0]
     4e5:      	vmovsd	xmm3, qword ptr [r9 - 0x1b0]
     4ee:      	vmulpd	ymm11, ymm10, ymm5
     4f2:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0x130] # xmm3 = xmm3[0],mem[0]
     4fb:      	vinsertf128	ymm7, ymm3, xmm0, 0x1
     501:      	vmulpd	ymm0, ymm9, ymm5
     505:      	vmovsd	xmm3, qword ptr [r9 - 0xa8]
     50e:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0x28] # xmm3 = xmm3[0],mem[0]
     514:      	vxorpd	xmm5, xmm5, xmm5
     518:      	vmulpd	ymm8, ymm4, ymm5
     51c:      	vmovsd	xmm12, qword ptr [r9 - 0x1a8]
     525:      	vmovhpd	xmm12, xmm12, qword ptr [r9 - 0x128] # xmm12 = xmm12[0],mem[0]
     52e:      	vaddpd	ymm2, ymm8, ymm2
     532:      	vmulpd	ymm13, ymm7, ymm5
     536:      	vinsertf128	ymm8, ymm12, xmm3, 0x1
     53c:      	vmulpd	ymm12, ymm8, ymm5
     540:      	vaddpd	ymm3, ymm11, ymm13
     545:      	vaddpd	ymm0, ymm12, ymm0
     549:      	vmulpd	ymm11, ymm9, ymm7
     54d:      	vmulpd	ymm12, ymm10, ymm8
     552:      	vsubpd	ymm11, ymm11, ymm12
     557:      	vmulpd	ymm12, ymm8, ymm6
     55b:      	vmulpd	ymm13, ymm9, ymm4
     55f:      	vmulpd	ymm14, ymm10, ymm4
     563:      	vsubpd	ymm12, ymm12, ymm13
     568:      	vmulpd	ymm13, ymm6, ymm7
     56c:      	vmulpd	ymm15, ymm6, ymm4
     570:      	vmovupd	ymmword ptr [rsp + 0x20], ymm4
     576:      	vmulpd	ymm10, ymm10, ymm7
     57a:      	vsubpd	ymm6, ymm14, ymm13
     57f:      	vmovsd	xmm13, qword ptr [r9 - 0xd8]
     588:      	vmovhpd	xmm13, xmm13, qword ptr [r9 - 0x58] # xmm13 = xmm13[0],mem[0]
     58e:      	vaddpd	ymm14, ymm15, ymm5
     592:      	vmulpd	ymm15, ymm4, ymm4
     596:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x158] # xmm1 = xmm1[0],mem[0]
     59f:      	vaddpd	ymm2, ymm11, ymm2
     5a3:      	vmovupd	ymmword ptr [rsp + 0x140], ymm2
     5ac:      	vmovsd	xmm2, qword ptr [r9 - 0xd0]
     5b5:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x50] # xmm2 = xmm2[0],mem[0]
     5bb:      	vaddpd	ymm3, ymm12, ymm3
     5bf:      	vmovupd	ymmword ptr [rsp + 0x120], ymm3
     5c8:      	vmovsd	xmm3, qword ptr [r9 - 0x1d0]
     5d1:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0x150] # xmm3 = xmm3[0],mem[0]
     5da:      	vaddpd	ymm0, ymm6, ymm0
     5de:      	vmovupd	ymmword ptr [rsp + 0x60], ymm0
     5e4:      	vmovsd	xmm0, qword ptr [r9 - 0xc8]
     5ed:      	vmovhpd	xmm11, xmm0, qword ptr [r9 - 0x48] # xmm11 = xmm0[0],mem[0]
     5f3:      	vaddpd	ymm5, ymm14, ymm10
     5f8:      	vmovsd	xmm10, qword ptr [r9 - 0x1c8]
     601:      	vmovhpd	xmm10, xmm10, qword ptr [r9 - 0x148] # xmm10 = xmm10[0],mem[0]
     60a:      	vmulpd	ymm12, ymm7, ymm7
     60e:      	vaddpd	ymm12, ymm15, ymm12
     613:      	vmovsd	xmm14, qword ptr [r9 - 0x80]
     619:      	vmovhpd	xmm0, xmm14, qword ptr [r9] # xmm0 = xmm14[0],mem[0]
     61e:      	vinsertf128	ymm15, ymm1, xmm13, 0x1
     624:      	vmovsd	xmm1, qword ptr [r9 - 0x180]
     62d:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x100] # xmm1 = xmm1[0],mem[0]
     636:      	vinsertf128	ymm14, ymm3, xmm2, 0x1
     63c:      	vmovsd	xmm2, qword ptr [r9 - 0x98]
     645:      	vmovhpd	xmm3, xmm2, qword ptr [r9 - 0x18] # xmm3 = xmm2[0],mem[0]
     64b:      	vinsertf128	ymm2, ymm10, xmm11, 0x1
     651:      	vmovsd	xmm10, qword ptr [r9 - 0x198]
     65a:      	vmovhpd	xmm11, xmm10, qword ptr [r9 - 0x118] # xmm11 = xmm10[0],mem[0]
     663:      	vinsertf128	ymm10, ymm1, xmm0, 0x1
     669:      	vinsertf128	ymm11, ymm11, xmm3, 0x1
     66f:      	vmulpd	ymm0, ymm8, ymm8
     674:      	vaddpd	ymm6, ymm12, ymm0
     678:      	vmovsd	xmm0, qword ptr [r9 - 0x90]
     681:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x10] # xmm0 = xmm0[0],mem[0]
     687:      	vmovsd	xmm1, qword ptr [r9 - 0x190]
     690:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0x110] # xmm1 = xmm1[0],mem[0]
     699:      	vmulpd	ymm12, ymm15, ymm10
     69e:      	vxorpd	xmm3, xmm3, xmm3
     6a2:      	vmulpd	ymm13, ymm11, ymm3
     6a6:      	vaddpd	ymm12, ymm12, ymm13
     6ab:      	vinsertf128	ymm1, ymm1, xmm0, 0x1
     6b1:      	vmulpd	ymm0, ymm9, ymm8
     6b6:      	vaddpd	ymm0, ymm5, ymm0
     6ba:      	vmovupd	ymmword ptr [rsp], ymm0
     6bf:      	vmovsd	xmm0, qword ptr [r9 - 0x88]
     6c8:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x8] # xmm0 = xmm0[0],mem[0]
     6ce:      	vmovsd	xmm9, qword ptr [r9 - 0x188]
     6d7:      	vmovhpd	xmm9, xmm9, qword ptr [r9 - 0x108] # xmm9 = xmm9[0],mem[0]
     6e0:      	vmulpd	ymm13, ymm14, ymm10
     6e5:      	vmulpd	ymm5, ymm1, ymm3
     6e9:      	vxorpd	xmm4, xmm4, xmm4
     6ed:      	vaddpd	ymm5, ymm13, ymm5
     6f1:      	vinsertf128	ymm3, ymm9, xmm0, 0x1
     6f7:      	vmovupd	ymm0, ymmword ptr [rsp + 0x40]
     6fd:      	vmulpd	ymm9, ymm0, ymm0
     701:      	vaddpd	ymm9, ymm9, ymm6
     705:      	vmulpd	ymm6, ymm10, ymm2
     709:      	vmulpd	ymm13, ymm3, ymm4
     70d:      	vaddpd	ymm4, ymm13, ymm6
     711:      	vmulpd	ymm13, ymm2, ymm1
     715:      	vmulpd	ymm6, ymm14, ymm3
     719:      	vsubpd	ymm6, ymm13, ymm6
     71d:      	vaddpd	ymm6, ymm12, ymm6
     721:      	vmovupd	ymmword ptr [rsp + 0x100], ymm6
     72a:      	vmulpd	ymm6, ymm15, ymm3
     72e:      	vmulpd	ymm13, ymm11, ymm2
     732:      	vsubpd	ymm6, ymm6, ymm13
     737:      	vaddpd	ymm5, ymm5, ymm6
     73b:      	vmovupd	ymmword ptr [rsp + 0xe0], ymm5
     744:      	vmulpd	ymm5, ymm14, ymm11
     749:      	vmulpd	ymm6, ymm15, ymm1
     74d:      	vsubpd	ymm5, ymm5, ymm6
     751:      	vxorpd	xmm13, xmm13, xmm13
     756:      	vmulpd	ymm6, ymm13, ymm0
     75a:      	vsubpd	ymm12, ymm6, ymmword ptr [rsp]
     75f:      	vmovupd	ymmword ptr [rsp + 0xc0], ymm12
     768:      	vaddpd	ymm4, ymm5, ymm4
     76c:      	vmovupd	ymmword ptr [rsp], ymm4
     771:      	vmovupd	ymm6, ymmword ptr [rsp + 0x80]
     77a:      	vxorpd	ymm4, ymm6, ymmword ptr [rsp + 0x20]
     780:      	vxorpd	ymm5, ymm7, ymm6
     784:      	vxorpd	ymm7, ymm8, ymm6
     788:      	vmulpd	ymm8, ymm15, ymm11
     78d:      	vdivpd	ymm15, ymm4, ymm9
     792:      	vaddpd	ymm4, ymm8, ymm13
     797:      	vdivpd	ymm8, ymm5, ymm9
     79c:      	vmulpd	ymm5, ymm14, ymm1
     7a0:      	vdivpd	ymm14, ymm7, ymm9
     7a5:      	vmovupd	ymmword ptr [rsp + 0x20], ymm14
     7ab:      	vaddpd	ymm4, ymm4, ymm5
     7af:      	vdivpd	ymm7, ymm0, ymm9
     7b4:      	vmulpd	ymm2, ymm2, ymm3
     7b8:      	vaddpd	ymm2, ymm4, ymm2
     7bc:      	vmulpd	ymm4, ymm11, ymm11
     7c1:      	vmulpd	ymm9, ymm1, ymm1
     7c5:      	vaddpd	ymm4, ymm9, ymm4
     7c9:      	vmulpd	ymm9, ymm3, ymm3
     7cd:      	vaddpd	ymm4, ymm9, ymm4
     7d1:      	vmulpd	ymm9, ymm10, ymm10
     7d6:      	vaddpd	ymm4, ymm9, ymm4
     7da:      	vmulpd	ymm9, ymm12, ymm14
     7df:      	vmulpd	ymm14, ymm7, ymmword ptr [rsp + 0x60]
     7e5:      	vaddpd	ymm0, ymm9, ymm14
     7ea:      	vmovupd	ymmword ptr [rsp + 0x40], ymm0
     7f0:      	vxorpd	ymm11, ymm11, ymm6
     7f4:      	vdivpd	ymm11, ymm11, ymm4
     7f8:      	vxorpd	ymm1, ymm1, ymm6
     7fc:      	vdivpd	ymm5, ymm1, ymm4
     800:      	vxorpd	ymm0, ymm3, ymm6
     804:      	vdivpd	ymm0, ymm0, ymm4
     808:      	vdivpd	ymm4, ymm10, ymm4
     80c:      	vmulpd	ymm10, ymm10, ymm13
     811:      	vsubpd	ymm2, ymm10, ymm2
     815:      	vmovupd	ymm13, ymmword ptr [rsp + 0x140]
     81e:      	vmulpd	ymm10, ymm13, ymm8
     823:      	vmovupd	ymm12, ymmword ptr [rsp + 0x120]
     82c:      	vmulpd	ymm14, ymm12, ymm15
     831:      	vsubpd	ymm10, ymm10, ymm14
     836:      	vmulpd	ymm14, ymm11, ymm2
     83a:      	vmovupd	ymm1, ymmword ptr [rsp + 0x100]
     843:      	vmulpd	ymm9, ymm1, ymm4
     847:      	vaddpd	ymm9, ymm14, ymm9
     84c:      	vmulpd	ymm14, ymm2, ymm5
     850:      	vmovupd	ymm3, ymmword ptr [rsp + 0xe0]
     859:      	vmulpd	ymm6, ymm3, ymm4
     85d:      	vaddpd	ymm6, ymm14, ymm6
     861:      	vmulpd	ymm2, ymm2, ymm0
     865:      	vmovupd	ymm14, ymmword ptr [rsp]
     86a:      	vmulpd	ymm4, ymm14, ymm4
     86e:      	vaddpd	ymm2, ymm2, ymm4
     872:      	vmovupd	ymmword ptr [rsp + 0xa0], ymm2
     87b:      	vmulpd	ymm2, ymm3, ymm0
     87f:      	vmovapd	ymm4, ymm3
     883:      	vmovapd	ymm3, ymm14
     887:      	vmulpd	ymm14, ymm14, ymm5
     88b:      	vsubpd	ymm2, ymm2, ymm14
     890:      	vmulpd	ymm3, ymm11, ymm3
     894:      	vmulpd	ymm0, ymm1, ymm0
     898:      	vsubpd	ymm3, ymm3, ymm0
     89c:      	vaddpd	ymm0, ymm10, ymmword ptr [rsp + 0x40]
     8a2:      	vmulpd	ymm1, ymm1, ymm5
     8a6:      	vmulpd	ymm10, ymm11, ymm4
     8aa:      	vsubpd	ymm10, ymm1, ymm10
     8af:      	vaddpd	ymm2, ymm9, ymm2
     8b3:      	vmovupd	ymm14, ymmword ptr [rsp + 0xc0]
     8bc:      	vmulpd	ymm1, ymm14, ymm15
     8c1:      	vmulpd	ymm9, ymm13, ymm7
     8c5:      	vaddpd	ymm9, ymm9, ymm1
     8c9:      	vaddpd	ymm1, ymm6, ymm3
     8cd:      	vmulpd	ymm3, ymm14, ymm8
     8d2:      	vmulpd	ymm5, ymm12, ymm7
     8d6:      	vaddpd	ymm5, ymm3, ymm5
     8da:      	vmovupd	ymm3, ymmword ptr [rsp + 0x60]
     8e0:      	vmulpd	ymm6, ymm15, ymm3
     8e4:      	vmulpd	ymm3, ymm8, ymm3
     8e8:      	vmovupd	ymm4, ymmword ptr [rsp + 0x20]
     8ee:      	vmulpd	ymm8, ymm12, ymm4
     8f2:      	vsubpd	ymm8, ymm8, ymm3
     8f6:      	vaddpd	ymm3, ymm10, ymmword ptr [rsp + 0xa0]
     8ff:      	vaddpd	ymm8, ymm9, ymm8
     904:      	vmulpd	ymm4, ymm13, ymm4
     908:      	vsubpd	ymm4, ymm6, ymm4
     90c:      	vaddpd	ymm5, ymm5, ymm4
     910:      	vunpckhpd	xmm4, xmm0, xmm2 # xmm4 = xmm0[1],xmm2[1]
     914:      	vinsertf128	ymm6, ymm4, xmm3, 0x1
     91a:      	vpermpd	ymm7, ymm1, 0x55        # ymm7 = ymm1[1,1,1,1]
     920:      	vblendpd	ymm4, ymm4, ymm7, 0xc   # ymm4 = ymm4[0,1],ymm7[2,3]
     926:      	vunpcklpd	ymm7, ymm0, ymm2 # ymm7 = ymm0[0],ymm2[0],ymm0[2],ymm2[2]
     92a:      	vextractf128	xmm9, ymm5, 0x1
     930:      	vextractf128	xmm10, ymm8, 0x1
     936:      	vblendpd	ymm4, ymm4, ymm6, 0xa   # ymm4 = ymm4[0],ymm6[1],ymm4[2],ymm6[3]
     93c:      	vunpcklpd	xmm6, xmm10, xmm9 # xmm6 = xmm10[0],xmm9[0]
     941:      	vinsertf128	ymm9, ymm5, xmm2, 0x1
     947:      	vinsertf128	ymm10, ymm8, xmm0, 0x1
     94d:      	vblendpd	ymm6, ymm6, ymm7, 0xc   # ymm6 = ymm6[0,1],ymm7[2,3]
     953:      	vunpcklpd	ymm7, ymm10, ymm9 # ymm7 = ymm10[0],ymm9[0],ymm10[2],ymm9[2]
     958:      	vperm2f128	ymm9, ymm3, ymm5, 0x31 # ymm9 = ymm3[2,3],ymm5[2,3]
     95e:      	vshufpd	ymm10, ymm8, ymm8, 0x4  # ymm10 = ymm8[0,0,3,2]
     964:      	vperm2f128	ymm10, ymm10, ymm1, 0x13 # ymm10 = ymm1[2,3],ymm10[2,3]
     96a:      	vshufpd	ymm9, ymm10, ymm9, 0x8  # ymm9 = ymm10[0],ymm9[0],ymm10[2],ymm9[3]
     970:      	vunpckhpd	xmm5, xmm8, xmm5 # xmm5 = xmm8[1],xmm5[1]
     974:      	vextractf128	xmm2, ymm2, 0x1
     97a:      	vperm2f128	ymm5, ymm1, ymm5, 0x20 # ymm5 = ymm1[0,1],ymm5[0,1]
     980:      	vextractf128	xmm0, ymm0, 0x1
     986:      	vunpckhpd	xmm0, xmm0, xmm2 # xmm0 = xmm0[1],xmm2[1]
     98a:      	vmovddup	xmm2, xmm3              # xmm2 = xmm3[0,0]
     98e:      	vblendpd	ymm2, ymm5, ymm2, 0x2   # ymm2 = ymm5[0],ymm2[1],ymm5[2,3]
     994:      	vshufpd	ymm1, ymm1, ymm1, 0x4   # ymm1 = ymm1[0,0,3,2]
     999:      	vblendpd	ymm0, ymm0, ymm1, 0xc   # ymm0 = ymm0[0,1],ymm1[2,3]
     99f:      	vblendpd	ymm0, ymm0, ymm3, 0x8   # ymm0 = ymm0[0,1,2],ymm3[3]
     9a5:      	vmovupd	ymmword ptr [r11 + 0x80], ymm9
     9ae:      	vmovupd	ymmword ptr [r11], ymm7
     9b3:      	vmovupd	ymmword ptr [r11 + 0x60], ymm6
     9b9:      	vmovupd	ymmword ptr [r11 + 0x40], ymm4
     9bf:      	vmovupd	ymmword ptr [r11 + 0xa0], ymm0
     9c8:      	vmovupd	ymmword ptr [r11 + 0x20], ymm2
     9ce:      	add	r9, 0x200
     9d5:      	add	r11, 0xc0
     9dc:      	add	r10, -0x4
     9e0:      	jne	0x400 <mag_general_rotate_Quatd2_independent+0x400>
     9e6:      	cmp	r8, rax
     9e9:      	je	0x366 <mag_general_rotate_Quatd2_independent+0x366>
     9ef:      	jmp	0x99 <mag_general_rotate_Quatd2_independent+0x99>

0000000000000000 <dex_assign_Quatf16_independent>:
       0:      	test	r8, r8
       3:      	je	0x1d2 <dex_assign_Quatf16_independent+0x1d2>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <dex_assign_Quatf16_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0x152 <dex_assign_Quatf16_independent+0x152>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x100
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x20]
      37:      	vmovaps	ymmword ptr [rdx + r10 - 0x20], ymm0
      3e:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x40]
      45:      	vmovaps	ymmword ptr [rdx + r10 - 0x40], ymm0
      4c:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x60]
      53:      	vmovaps	ymmword ptr [rdx + r10 - 0x60], ymm0
      5a:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x80]
      61:      	vmovaps	ymmword ptr [rdx + r10 - 0x80], ymm0
      68:      	vmovaps	ymm0, ymmword ptr [rcx + r10 - 0x100]
      72:      	vmovaps	ymm1, ymmword ptr [rcx + r10 - 0xe0]
      7c:      	vmovaps	ymm2, ymmword ptr [rcx + r10 - 0xc0]
      86:      	vmovaps	ymm3, ymmword ptr [rcx + r10 - 0xa0]
      90:      	vmovaps	ymmword ptr [rdx + r10 - 0xa0], ymm3
      9a:      	vmovaps	ymmword ptr [rdx + r10 - 0xc0], ymm2
      a4:      	vmovaps	ymmword ptr [rdx + r10 - 0xe0], ymm1
      ae:      	vmovaps	ymmword ptr [rdx + r10 - 0x100], ymm0
      b8:      	vmovaps	ymm0, ymmword ptr [rcx + r10]
      be:      	vmovaps	ymm1, ymmword ptr [rcx + r10 + 0x20]
      c5:      	vmovaps	ymm2, ymmword ptr [rcx + r10 + 0x40]
      cc:      	vmovaps	ymm3, ymmword ptr [rcx + r10 + 0x60]
      d3:      	vmovaps	ymmword ptr [rdx + r10], ymm0
      d9:      	vmovaps	ymmword ptr [rdx + r10 + 0x20], ymm1
      e0:      	vmovaps	ymmword ptr [rdx + r10 + 0x40], ymm2
      e7:      	vmovaps	ymmword ptr [rdx + r10 + 0x60], ymm3
      ee:      	vmovaps	ymm0, ymmword ptr [rcx + r10 + 0x80]
      f8:      	vmovaps	ymmword ptr [rdx + r10 + 0x80], ymm0
     102:      	vmovaps	ymm0, ymmword ptr [rcx + r10 + 0xa0]
     10c:      	vmovaps	ymmword ptr [rdx + r10 + 0xa0], ymm0
     116:      	vmovaps	ymm0, ymmword ptr [rcx + r10 + 0xc0]
     120:      	vmovaps	ymmword ptr [rdx + r10 + 0xc0], ymm0
     12a:      	vmovaps	ymm0, ymmword ptr [rcx + r10 + 0xe0]
     134:      	vmovaps	ymmword ptr [rdx + r10 + 0xe0], ymm0
     13e:      	add	rax, 0x2
     142:      	add	r10, 0x200
     149:      	cmp	r9, rax
     14c:      	jne	0x30 <dex_assign_Quatf16_independent+0x30>
     152:      	test	r8b, 0x1
     156:      	je	0x1d2 <dex_assign_Quatf16_independent+0x1d2>
     158:      	shl	rax, 0x8
     15c:      	vmovaps	ymm0, ymmword ptr [rcx + rax + 0xe0]
     165:      	vmovaps	ymmword ptr [rdx + rax + 0xe0], ymm0
     16e:      	vmovaps	ymm0, ymmword ptr [rcx + rax + 0xc0]
     177:      	vmovaps	ymmword ptr [rdx + rax + 0xc0], ymm0
     180:      	vmovaps	ymm0, ymmword ptr [rcx + rax + 0xa0]
     189:      	vmovaps	ymmword ptr [rdx + rax + 0xa0], ymm0
     192:      	vmovaps	ymm0, ymmword ptr [rcx + rax + 0x80]
     19b:      	vmovaps	ymmword ptr [rdx + rax + 0x80], ymm0
     1a4:      	vmovaps	ymm0, ymmword ptr [rcx + rax]
     1a9:      	vmovaps	ymm1, ymmword ptr [rcx + rax + 0x20]
     1af:      	vmovaps	ymm2, ymmword ptr [rcx + rax + 0x40]
     1b5:      	vmovaps	ymm3, ymmword ptr [rcx + rax + 0x60]
     1bb:      	vmovaps	ymmword ptr [rdx + rax + 0x60], ymm3
     1c1:      	vmovaps	ymmword ptr [rdx + rax + 0x40], ymm2
     1c7:      	vmovaps	ymmword ptr [rdx + rax + 0x20], ymm1
     1cd:      	vmovaps	ymmword ptr [rdx + rax], ymm0
     1d2:      	vzeroupper
     1d5:      	ret

0000000000000000 <mag_assign_Quatf16_independent>:
       0:      	test	r8, r8
       3:      	je	0x107 <mag_assign_Quatf16_independent+0x107>
       9:      	mov	eax, 0xf0
       e:      	nop
      10:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0xf0]
      19:      	vmovups	xmmword ptr [rdx + rax - 0xf0], xmm0
      22:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0xe0]
      2b:      	vmovups	xmmword ptr [rdx + rax - 0xe0], xmm0
      34:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0xd0]
      3d:      	vmovups	xmmword ptr [rdx + rax - 0xd0], xmm0
      46:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0xc0]
      4f:      	vmovups	xmmword ptr [rdx + rax - 0xc0], xmm0
      58:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0xb0]
      61:      	vmovups	xmmword ptr [rdx + rax - 0xb0], xmm0
      6a:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0xa0]
      73:      	vmovups	xmmword ptr [rdx + rax - 0xa0], xmm0
      7c:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x90]
      85:      	vmovups	xmmword ptr [rdx + rax - 0x90], xmm0
      8e:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x80]
      94:      	vmovups	xmmword ptr [rdx + rax - 0x80], xmm0
      9a:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x70]
      a0:      	vmovups	xmmword ptr [rdx + rax - 0x70], xmm0
      a6:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x60]
      ac:      	vmovups	xmmword ptr [rdx + rax - 0x60], xmm0
      b2:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x50]
      b8:      	vmovups	xmmword ptr [rdx + rax - 0x50], xmm0
      be:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x40]
      c4:      	vmovups	xmmword ptr [rdx + rax - 0x40], xmm0
      ca:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x30]
      d0:      	vmovups	xmmword ptr [rdx + rax - 0x30], xmm0
      d6:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x20]
      dc:      	vmovups	xmmword ptr [rdx + rax - 0x20], xmm0
      e2:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x10]
      e8:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm0
      ee:      	vmovups	xmm0, xmmword ptr [rcx + rax]
      f3:      	vmovups	xmmword ptr [rdx + rax], xmm0
      f8:      	add	rax, 0x100
      fe:      	dec	r8
     101:      	jne	0x10 <mag_assign_Quatf16_independent+0x10>
     107:      	ret

0000000000000000 <dex_identity_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x120 <dex_identity_Quatf8_independent+0x120>
       9:      	mov	eax, r8d
       c:      	and	eax, 0x3
       f:      	cmp	r8, 0x4
      13:      	jae	0x1c <dex_identity_Quatf8_independent+0x1c>
      15:      	xor	ecx, ecx
      17:      	jmp	0xd4 <dex_identity_Quatf8_independent+0xd4>
      1c:      	and	r8, -0x4
      20:      	lea	r9, [rdx + 0x1e0]
      27:      	xor	ecx, ecx
      29:      	vxorps	xmm0, xmm0, xmm0
      2d:      	vbroadcastss	ymm1, dword ptr [rip] # 0x36 <dex_identity_Quatf8_independent+0x36>
		0000000000000032:  IMAGE_REL_AMD64_REL32	__real@3f800000
      36:      	nop	word ptr cs:[rax + rax]
      40:      	vmovaps	ymmword ptr [r9 - 0x1a0], ymm0
      49:      	vmovaps	ymmword ptr [r9 - 0x1c0], ymm0
      52:      	vmovaps	ymmword ptr [r9 - 0x1e0], ymm0
      5b:      	vmovaps	ymmword ptr [r9 - 0x180], ymm1
      64:      	vmovaps	ymmword ptr [r9 - 0x160], ymm0
      6d:      	vmovaps	ymmword ptr [r9 - 0x140], ymm0
      76:      	vmovaps	ymmword ptr [r9 - 0x120], ymm0
      7f:      	vmovaps	ymmword ptr [r9 - 0x100], ymm1
      88:      	vmovaps	ymmword ptr [r9 - 0xe0], ymm0
      91:      	vmovaps	ymmword ptr [r9 - 0xc0], ymm0
      9a:      	vmovaps	ymmword ptr [r9 - 0xa0], ymm0
      a3:      	vmovaps	ymmword ptr [r9 - 0x80], ymm1
      a9:      	vmovaps	ymmword ptr [r9 - 0x60], ymm0
      af:      	vmovaps	ymmword ptr [r9 - 0x40], ymm0
      b5:      	vmovaps	ymmword ptr [r9 - 0x20], ymm0
      bb:      	vmovaps	ymmword ptr [r9], ymm1
      c0:      	add	rcx, 0x4
      c4:      	add	r9, 0x200
      cb:      	cmp	r8, rcx
      ce:      	jne	0x40 <dex_identity_Quatf8_independent+0x40>
      d4:      	test	rax, rax
      d7:      	je	0x120 <dex_identity_Quatf8_independent+0x120>
      d9:      	shl	rcx, 0x7
      dd:      	add	rdx, rcx
      e0:      	shl	eax, 0x7
      e3:      	xor	ecx, ecx
      e5:      	vxorps	xmm0, xmm0, xmm0
      e9:      	vbroadcastss	ymm1, dword ptr [rip] # 0xf2 <dex_identity_Quatf8_independent+0xf2>
		00000000000000ee:  IMAGE_REL_AMD64_REL32	__real@3f800000
      f2:      	nop	word ptr cs:[rax + rax]
     100:      	vmovaps	ymmword ptr [rdx + rcx + 0x40], ymm0
     106:      	vmovaps	ymmword ptr [rdx + rcx + 0x20], ymm0
     10c:      	vmovaps	ymmword ptr [rdx + rcx], ymm0
     111:      	vmovaps	ymmword ptr [rdx + rcx + 0x60], ymm1
     117:      	sub	rcx, -0x80
     11b:      	cmp	rax, rcx
     11e:      	jne	0x100 <dex_identity_Quatf8_independent+0x100>
     120:      	vzeroupper
     123:      	ret

0000000000000000 <mag_identity_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x50 <mag_identity_Quatf8_independent+0x50>
       5:      	add	rdx, 0x7c
       9:      	movabs	rax, 0x3f80000000000000
      13:      	vbroadcastf128	ymm0, xmmword ptr [rip] # ymm0 = mem[0,1,0,1]
                                                # 0x1c <mag_identity_Quatf8_independent+0x1c>
		0000000000000018:  IMAGE_REL_AMD64_REL32	__xmm@00000000000000003f80000000000000
      1c:      	nop	dword ptr [rax]
      20:      	mov	qword ptr [rdx - 0x74], rax
      24:      	mov	qword ptr [rdx - 0x7c], 0x0
      2c:      	vmovups	ymmword ptr [rdx - 0x64], ymm0
      31:      	mov	qword ptr [rdx - 0x6c], 0x0
      39:      	vmovups	ymmword ptr [rdx - 0x44], ymm0
      3e:      	vmovups	ymmword ptr [rdx - 0x24], ymm0
      43:      	mov	qword ptr [rdx - 0x4], rax
      47:      	sub	rdx, -0x80
      4b:      	dec	r8
      4e:      	jne	0x20 <mag_identity_Quatf8_independent+0x20>
      50:      	vzeroupper
      53:      	ret

0000000000000000 <dex_normalized_Quatf8_independent>:
       0:      	sub	rsp, 0x48
       4:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      16:      	vmovaps	xmmword ptr [rsp], xmm6
      1b:      	test	r8, r8
      1e:      	je	0xb0 <dex_normalized_Quatf8_independent+0xb0>
      24:      	mov	eax, 0x60
      29:      	vbroadcastss	ymm0, dword ptr [rip] # 0x32 <dex_normalized_Quatf8_independent+0x32>
		000000000000002e:  IMAGE_REL_AMD64_REL32	__real@34000000
      32:      	vbroadcastss	ymm1, dword ptr [rip] # 0x3b <dex_normalized_Quatf8_independent+0x3b>
		0000000000000037:  IMAGE_REL_AMD64_REL32	__real@3f800000
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovaps	ymm2, ymmword ptr [rcx + rax - 0x60]
      46:      	vmovaps	ymm3, ymmword ptr [rcx + rax - 0x40]
      4c:      	vmovaps	ymm4, ymmword ptr [rcx + rax - 0x20]
      52:      	vmovaps	ymm5, ymmword ptr [rcx + rax]
      57:      	vmulps	ymm6, ymm5, ymm5
      5b:      	vmulps	ymm7, ymm4, ymm4
      5f:      	vmulps	ymm8, ymm3, ymm3
      63:      	vmulps	ymm9, ymm2, ymm2
      67:      	vaddps	ymm8, ymm9, ymm8
      6c:      	vaddps	ymm7, ymm8, ymm7
      70:      	vaddps	ymm6, ymm7, ymm6
      74:      	vsqrtps	ymm6, ymm6
      78:      	vaddps	ymm6, ymm6, ymm0
      7c:      	vdivps	ymm6, ymm1, ymm6
      80:      	vmulps	ymm2, ymm2, ymm6
      84:      	vmulps	ymm3, ymm3, ymm6
      88:      	vmulps	ymm4, ymm4, ymm6
      8c:      	vmulps	ymm5, ymm5, ymm6
      90:      	vmovaps	ymmword ptr [rdx + rax - 0x60], ymm2
      96:      	vmovaps	ymmword ptr [rdx + rax - 0x40], ymm3
      9c:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm4
      a2:      	vmovaps	ymmword ptr [rdx + rax], ymm5
      a7:      	sub	rax, -0x80
      ab:      	dec	r8
      ae:      	jne	0x40 <dex_normalized_Quatf8_independent+0x40>
      b0:      	vmovaps	xmm6, xmmword ptr [rsp]
      b5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      bb:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      c1:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      c7:      	add	rsp, 0x48
      cb:      	vzeroupper
      ce:      	ret

0000000000000000 <mag_normalized_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x203 <mag_normalized_Quatf8_independent+0x203>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <mag_normalized_Quatf8_independent+0x33>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x7
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x204 <mag_normalized_Quatf8_independent+0x204>
      33:      	xor	eax, eax
      35:      	sub	r8, rax
      38:      	shl	rax, 0x7
      3c:      	or	rax, 0x70
      40:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x70]
      46:      	vmulps	xmm1, xmm0, xmm0
      4a:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      4f:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      54:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      58:      	vaddss	xmm1, xmm1, xmm4
      5c:      	vaddss	xmm1, xmm1, xmm3
      60:      	vaddss	xmm1, xmm1, xmm2
      64:      	vsqrtss	xmm1, xmm1, xmm1
      68:      	vbroadcastss	xmm1, xmm1
      6d:      	vdivps	xmm0, xmm0, xmm1
      71:      	vmovups	xmmword ptr [rdx + rax - 0x70], xmm0
      77:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x60]
      7d:      	vmulps	xmm1, xmm0, xmm0
      81:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      86:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      8b:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      8f:      	vaddss	xmm1, xmm1, xmm4
      93:      	vaddss	xmm1, xmm1, xmm3
      97:      	vaddss	xmm1, xmm1, xmm2
      9b:      	vsqrtss	xmm1, xmm1, xmm1
      9f:      	vbroadcastss	xmm1, xmm1
      a4:      	vdivps	xmm0, xmm0, xmm1
      a8:      	vmovups	xmmword ptr [rdx + rax - 0x60], xmm0
      ae:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x50]
      b4:      	vmulps	xmm1, xmm0, xmm0
      b8:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      bd:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      c2:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      c6:      	vaddss	xmm1, xmm1, xmm4
      ca:      	vaddss	xmm1, xmm1, xmm3
      ce:      	vaddss	xmm1, xmm1, xmm2
      d2:      	vsqrtss	xmm1, xmm1, xmm1
      d6:      	vbroadcastss	xmm1, xmm1
      db:      	vdivps	xmm0, xmm0, xmm1
      df:      	vmovups	xmmword ptr [rdx + rax - 0x50], xmm0
      e5:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x40]
      eb:      	vmulps	xmm1, xmm0, xmm0
      ef:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      f4:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      f9:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      fd:      	vaddss	xmm1, xmm1, xmm4
     101:      	vaddss	xmm1, xmm1, xmm3
     105:      	vaddss	xmm1, xmm1, xmm2
     109:      	vsqrtss	xmm1, xmm1, xmm1
     10d:      	vbroadcastss	xmm1, xmm1
     112:      	vdivps	xmm0, xmm0, xmm1
     116:      	vmovups	xmmword ptr [rdx + rax - 0x40], xmm0
     11c:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x30]
     122:      	vmulps	xmm1, xmm0, xmm0
     126:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     12b:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     130:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     134:      	vaddss	xmm1, xmm1, xmm4
     138:      	vaddss	xmm1, xmm1, xmm3
     13c:      	vaddss	xmm1, xmm1, xmm2
     140:      	vsqrtss	xmm1, xmm1, xmm1
     144:      	vbroadcastss	xmm1, xmm1
     149:      	vdivps	xmm0, xmm0, xmm1
     14d:      	vmovups	xmmword ptr [rdx + rax - 0x30], xmm0
     153:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x20]
     159:      	vmulps	xmm1, xmm0, xmm0
     15d:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     162:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     167:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     16b:      	vaddss	xmm1, xmm1, xmm4
     16f:      	vaddss	xmm1, xmm1, xmm3
     173:      	vaddss	xmm1, xmm1, xmm2
     177:      	vsqrtss	xmm1, xmm1, xmm1
     17b:      	vbroadcastss	xmm1, xmm1
     180:      	vdivps	xmm0, xmm0, xmm1
     184:      	vmovups	xmmword ptr [rdx + rax - 0x20], xmm0
     18a:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x10]
     190:      	vmulps	xmm1, xmm0, xmm0
     194:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     199:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     19e:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     1a2:      	vaddss	xmm1, xmm1, xmm4
     1a6:      	vaddss	xmm1, xmm1, xmm3
     1aa:      	vaddss	xmm1, xmm1, xmm2
     1ae:      	vsqrtss	xmm1, xmm1, xmm1
     1b2:      	vbroadcastss	xmm1, xmm1
     1b7:      	vdivps	xmm0, xmm0, xmm1
     1bb:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm0
     1c1:      	vmovups	xmm0, xmmword ptr [rcx + rax]
     1c6:      	vmulps	xmm1, xmm0, xmm0
     1ca:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     1cf:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     1d4:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     1d8:      	vaddss	xmm1, xmm1, xmm4
     1dc:      	vaddss	xmm1, xmm1, xmm3
     1e0:      	vaddss	xmm1, xmm1, xmm2
     1e4:      	vsqrtss	xmm1, xmm1, xmm1
     1e8:      	vbroadcastss	xmm1, xmm1
     1ed:      	vdivps	xmm0, xmm0, xmm1
     1f1:      	vmovups	xmmword ptr [rdx + rax], xmm0
     1f6:      	sub	rax, -0x80
     1fa:      	dec	r8
     1fd:      	jne	0x40 <mag_normalized_Quatf8_independent+0x40>
     203:      	ret
     204:      	mov	rax, r8
     207:      	and	rax, -0x4
     20b:      	lea	r9, [rcx + 0x1fc]
     212:      	xor	r10d, r10d
     215:      	mov	r11, rax
     218:      	nop	dword ptr [rax + rax]
     220:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1fc]
     22a:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1f8]
     234:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1f4]
     23e:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1f0]
     248:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x17c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     253:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xfc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     25e:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x7c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     266:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x178], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     271:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xf8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     27c:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x78], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     284:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x174], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     28f:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xf4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     29a:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x74], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     2a2:      	vmulps	xmm4, xmm0, xmm0
     2a6:      	vmulps	xmm5, xmm1, xmm1
     2aa:      	vaddps	xmm4, xmm4, xmm5
     2ae:      	vmulps	xmm5, xmm2, xmm2
     2b2:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x170], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     2bd:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xf0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     2c8:      	vaddps	xmm4, xmm4, xmm5
     2cc:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x70], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     2d4:      	vmulps	xmm5, xmm3, xmm3
     2d8:      	vaddps	xmm4, xmm4, xmm5
     2dc:      	vsqrtps	xmm4, xmm4
     2e0:      	vdivps	xmm0, xmm0, xmm4
     2e4:      	vdivps	xmm1, xmm1, xmm4
     2e8:      	vdivps	xmm2, xmm2, xmm4
     2ec:      	vdivps	xmm3, xmm3, xmm4
     2f0:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     2f4:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     2f8:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     2fd:      	vmovups	xmmword ptr [rdx + r10], xmm4
     303:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     309:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     30e:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     314:      	vmovups	xmmword ptr [rdx + r10 + 0x80], xmm4
     31e:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     322:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     328:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     32e:      	vmovups	xmmword ptr [rdx + r10 + 0x100], xmm4
     338:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     33d:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     342:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     348:      	vmovups	xmmword ptr [rdx + r10 + 0x180], xmm0
     352:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1ec]
     35c:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1e8]
     366:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1e4]
     370:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1e0]
     37a:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x16c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     385:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xec], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     390:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x6c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     398:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x168], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     3a3:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xe8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     3ae:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x68], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     3b6:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x164], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     3c1:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xe4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     3cc:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x64], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     3d4:      	vmulps	xmm4, xmm0, xmm0
     3d8:      	vmulps	xmm5, xmm1, xmm1
     3dc:      	vaddps	xmm4, xmm4, xmm5
     3e0:      	vmulps	xmm5, xmm2, xmm2
     3e4:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x160], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     3ef:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xe0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     3fa:      	vaddps	xmm4, xmm4, xmm5
     3fe:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x60], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     406:      	vmulps	xmm5, xmm3, xmm3
     40a:      	vaddps	xmm4, xmm4, xmm5
     40e:      	vsqrtps	xmm4, xmm4
     412:      	vdivps	xmm0, xmm0, xmm4
     416:      	vdivps	xmm1, xmm1, xmm4
     41a:      	vdivps	xmm2, xmm2, xmm4
     41e:      	vdivps	xmm3, xmm3, xmm4
     422:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     426:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     42a:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     42f:      	vmovups	xmmword ptr [rdx + r10 + 0x10], xmm4
     436:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     43c:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     441:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     447:      	vmovups	xmmword ptr [rdx + r10 + 0x90], xmm4
     451:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     455:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     45b:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     461:      	vmovups	xmmword ptr [rdx + r10 + 0x110], xmm4
     46b:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     470:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     475:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     47b:      	vmovups	xmmword ptr [rdx + r10 + 0x190], xmm0
     485:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1dc]
     48f:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1d8]
     499:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1d4]
     4a3:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1d0]
     4ad:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x15c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     4b8:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xdc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     4c3:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x5c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     4cb:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x158], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     4d6:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xd8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     4e1:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x58], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     4e9:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x154], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     4f4:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xd4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     4ff:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x54], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     507:      	vmulps	xmm4, xmm0, xmm0
     50b:      	vmulps	xmm5, xmm1, xmm1
     50f:      	vaddps	xmm4, xmm4, xmm5
     513:      	vmulps	xmm5, xmm2, xmm2
     517:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x150], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     522:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xd0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     52d:      	vaddps	xmm4, xmm4, xmm5
     531:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x50], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     539:      	vmulps	xmm5, xmm3, xmm3
     53d:      	vaddps	xmm4, xmm4, xmm5
     541:      	vsqrtps	xmm4, xmm4
     545:      	vdivps	xmm0, xmm0, xmm4
     549:      	vdivps	xmm1, xmm1, xmm4
     54d:      	vdivps	xmm2, xmm2, xmm4
     551:      	vdivps	xmm3, xmm3, xmm4
     555:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     559:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     55d:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     562:      	vmovups	xmmword ptr [rdx + r10 + 0x20], xmm4
     569:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     56f:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     574:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     57a:      	vmovups	xmmword ptr [rdx + r10 + 0xa0], xmm4
     584:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     588:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     58e:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     594:      	vmovups	xmmword ptr [rdx + r10 + 0x120], xmm4
     59e:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     5a3:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     5a8:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     5ae:      	vmovups	xmmword ptr [rdx + r10 + 0x1a0], xmm0
     5b8:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1cc]
     5c2:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1c8]
     5cc:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1c4]
     5d6:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1c0]
     5e0:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x14c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     5eb:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xcc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     5f6:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x4c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     5fe:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x148], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     609:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xc8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     614:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x48], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     61c:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x144], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     627:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xc4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     632:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x44], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     63a:      	vmulps	xmm4, xmm0, xmm0
     63e:      	vmulps	xmm5, xmm1, xmm1
     642:      	vaddps	xmm4, xmm4, xmm5
     646:      	vmulps	xmm5, xmm2, xmm2
     64a:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x140], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     655:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xc0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     660:      	vaddps	xmm4, xmm4, xmm5
     664:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x40], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     66c:      	vmulps	xmm5, xmm3, xmm3
     670:      	vaddps	xmm4, xmm4, xmm5
     674:      	vsqrtps	xmm4, xmm4
     678:      	vdivps	xmm0, xmm0, xmm4
     67c:      	vdivps	xmm1, xmm1, xmm4
     680:      	vdivps	xmm2, xmm2, xmm4
     684:      	vdivps	xmm3, xmm3, xmm4
     688:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     68c:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     690:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     695:      	vmovups	xmmword ptr [rdx + r10 + 0x30], xmm4
     69c:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     6a2:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     6a7:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     6ad:      	vmovups	xmmword ptr [rdx + r10 + 0xb0], xmm4
     6b7:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     6bb:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     6c1:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     6c7:      	vmovups	xmmword ptr [rdx + r10 + 0x130], xmm4
     6d1:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     6d6:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     6db:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     6e1:      	vmovups	xmmword ptr [rdx + r10 + 0x1b0], xmm0
     6eb:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1bc]
     6f5:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1b8]
     6ff:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1b4]
     709:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1b0]
     713:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x13c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     71e:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xbc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     729:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x3c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     731:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x138], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     73c:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xb8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     747:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x38], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     74f:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x134], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     75a:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xb4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     765:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x34], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     76d:      	vmulps	xmm4, xmm0, xmm0
     771:      	vmulps	xmm5, xmm1, xmm1
     775:      	vaddps	xmm4, xmm4, xmm5
     779:      	vmulps	xmm5, xmm2, xmm2
     77d:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x130], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     788:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xb0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     793:      	vaddps	xmm4, xmm4, xmm5
     797:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x30], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     79f:      	vmulps	xmm5, xmm3, xmm3
     7a3:      	vaddps	xmm4, xmm4, xmm5
     7a7:      	vsqrtps	xmm4, xmm4
     7ab:      	vdivps	xmm0, xmm0, xmm4
     7af:      	vdivps	xmm1, xmm1, xmm4
     7b3:      	vdivps	xmm2, xmm2, xmm4
     7b7:      	vdivps	xmm3, xmm3, xmm4
     7bb:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     7bf:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     7c3:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     7c8:      	vmovups	xmmword ptr [rdx + r10 + 0x40], xmm4
     7cf:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     7d5:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     7da:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     7e0:      	vmovups	xmmword ptr [rdx + r10 + 0xc0], xmm4
     7ea:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     7ee:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     7f4:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     7fa:      	vmovups	xmmword ptr [rdx + r10 + 0x140], xmm4
     804:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     809:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     80e:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     814:      	vmovups	xmmword ptr [rdx + r10 + 0x1c0], xmm0
     81e:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1ac]
     828:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1a8]
     832:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1a4]
     83c:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1a0]
     846:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x12c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     851:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xac], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     85c:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x2c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     864:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x128], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     86f:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xa8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     87a:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x28], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     882:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x124], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     88d:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xa4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     898:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x24], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     8a0:      	vmulps	xmm4, xmm0, xmm0
     8a4:      	vmulps	xmm5, xmm1, xmm1
     8a8:      	vaddps	xmm4, xmm4, xmm5
     8ac:      	vmulps	xmm5, xmm2, xmm2
     8b0:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x120], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     8bb:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xa0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     8c6:      	vaddps	xmm4, xmm4, xmm5
     8ca:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x20], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     8d2:      	vmulps	xmm5, xmm3, xmm3
     8d6:      	vaddps	xmm4, xmm4, xmm5
     8da:      	vsqrtps	xmm4, xmm4
     8de:      	vdivps	xmm0, xmm0, xmm4
     8e2:      	vdivps	xmm1, xmm1, xmm4
     8e6:      	vdivps	xmm2, xmm2, xmm4
     8ea:      	vdivps	xmm3, xmm3, xmm4
     8ee:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     8f2:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     8f6:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     8fb:      	vmovups	xmmword ptr [rdx + r10 + 0x50], xmm4
     902:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     908:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     90d:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     913:      	vmovups	xmmword ptr [rdx + r10 + 0xd0], xmm4
     91d:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     921:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     927:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     92d:      	vmovups	xmmword ptr [rdx + r10 + 0x150], xmm4
     937:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     93c:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     941:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     947:      	vmovups	xmmword ptr [rdx + r10 + 0x1d0], xmm0
     951:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x19c]
     95b:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x198]
     965:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x194]
     96f:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x190]
     979:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x11c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     984:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x9c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     98f:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x1c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     997:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x118], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     9a2:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x98], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     9ad:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x18], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     9b5:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x114], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     9c0:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x94], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     9cb:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x14], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     9d3:      	vmulps	xmm4, xmm0, xmm0
     9d7:      	vmulps	xmm5, xmm1, xmm1
     9db:      	vaddps	xmm4, xmm4, xmm5
     9df:      	vmulps	xmm5, xmm2, xmm2
     9e3:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x110], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     9ee:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x90], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     9f9:      	vaddps	xmm4, xmm4, xmm5
     9fd:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     a05:      	vmulps	xmm5, xmm3, xmm3
     a09:      	vaddps	xmm4, xmm4, xmm5
     a0d:      	vsqrtps	xmm4, xmm4
     a11:      	vdivps	xmm0, xmm0, xmm4
     a15:      	vdivps	xmm1, xmm1, xmm4
     a19:      	vdivps	xmm2, xmm2, xmm4
     a1d:      	vdivps	xmm3, xmm3, xmm4
     a21:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     a25:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     a29:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     a2e:      	vmovups	xmmword ptr [rdx + r10 + 0x60], xmm4
     a35:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     a3b:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     a40:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     a46:      	vmovups	xmmword ptr [rdx + r10 + 0xe0], xmm4
     a50:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     a54:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     a5a:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     a60:      	vmovups	xmmword ptr [rdx + r10 + 0x160], xmm4
     a6a:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     a6f:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     a74:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     a7a:      	vmovups	xmmword ptr [rdx + r10 + 0x1e0], xmm0
     a84:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x18c]
     a8e:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x188]
     a98:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x184]
     aa2:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x180]
     aac:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x10c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     ab7:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x8c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     ac2:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xc], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     aca:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x108], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     ad5:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x88], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     ae0:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x8], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     ae8:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x104], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     af3:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x84], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     afe:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x4], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     b06:      	vmulps	xmm4, xmm0, xmm0
     b0a:      	vmulps	xmm5, xmm1, xmm1
     b0e:      	vaddps	xmm4, xmm4, xmm5
     b12:      	vmulps	xmm5, xmm2, xmm2
     b16:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x100], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     b21:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x80], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     b29:      	vaddps	xmm4, xmm4, xmm5
     b2d:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     b34:      	vmulps	xmm5, xmm3, xmm3
     b38:      	vaddps	xmm4, xmm4, xmm5
     b3c:      	vsqrtps	xmm4, xmm4
     b40:      	vdivps	xmm0, xmm0, xmm4
     b44:      	vdivps	xmm1, xmm1, xmm4
     b48:      	vdivps	xmm2, xmm2, xmm4
     b4c:      	vdivps	xmm3, xmm3, xmm4
     b50:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     b54:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     b58:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     b5d:      	vmovups	xmmword ptr [rdx + r10 + 0x70], xmm4
     b64:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     b6a:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     b6f:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     b75:      	vmovups	xmmword ptr [rdx + r10 + 0xf0], xmm4
     b7f:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     b83:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     b89:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     b8f:      	vmovups	xmmword ptr [rdx + r10 + 0x170], xmm4
     b99:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     b9e:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     ba3:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     ba9:      	vmovups	xmmword ptr [rdx + r10 + 0x1f0], xmm0
     bb3:      	add	r10, 0x200
     bba:      	add	r11, -0x4
     bbe:      	jne	0x220 <mag_normalized_Quatf8_independent+0x220>
     bc4:      	cmp	r8, rax
     bc7:      	je	0x203 <mag_normalized_Quatf8_independent+0x203>
     bcd:      	jmp	0x35 <mag_normalized_Quatf8_independent+0x35>

0000000000000000 <dex_normalizex_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x67 <dex_normalizex_Quatf_independent+0x67>
       5:      	xor	eax, eax
       7:      	vmovss	xmm0, dword ptr [rip]   # 0xf <dex_normalizex_Quatf_independent+0xf>
		000000000000000b:  IMAGE_REL_AMD64_REL32	__real@4b000000
       f:      	vxorps	xmm1, xmm1, xmm1
      13:      	vmovss	xmm2, dword ptr [rip]   # 0x1b <dex_normalizex_Quatf_independent+0x1b>
		0000000000000017:  IMAGE_REL_AMD64_REL32	__real@3f800000
      1b:      	jmp	0x37 <dex_normalizex_Quatf_independent+0x37>
      1d:      	nop	dword ptr [rax]
      20:      	vbroadcastss	xmm4, xmm4
      25:      	vmulps	xmm3, xmm3, xmm4
      29:      	vmovaps	xmmword ptr [rdx + rax], xmm3
      2e:      	add	rax, 0x10
      32:      	dec	r8
      35:      	je	0x67 <dex_normalizex_Quatf_independent+0x67>
      37:      	vmovaps	xmm3, xmmword ptr [rcx + rax]
      3c:      	vmulps	xmm4, xmm3, xmm3
      40:      	vshufpd	xmm5, xmm4, xmm4, 0x1   # xmm5 = xmm4[1,0]
      45:      	vaddps	xmm4, xmm4, xmm5
      49:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
      4d:      	vaddss	xmm5, xmm4, xmm5
      51:      	vucomiss	xmm5, xmm1
      55:      	vmovaps	xmm4, xmm0
      59:      	jne	0x5d <dex_normalizex_Quatf_independent+0x5d>
      5b:      	jnp	0x20 <dex_normalizex_Quatf_independent+0x20>
      5d:      	vsqrtss	xmm4, xmm5, xmm5
      61:      	vdivss	xmm4, xmm2, xmm4
      65:      	jmp	0x20 <dex_normalizex_Quatf_independent+0x20>
      67:      	ret

0000000000000000 <mag_normalizex_Quatf_independent>:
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
      4b:      	je	0xbe <mag_normalizex_Quatf_independent+0xbe>
      4d:      	cmp	r8, 0x8
      51:      	jb	0x77 <mag_normalizex_Quatf_independent+0x77>
      53:      	mov	rax, r8
      56:      	shl	rax, 0x4
      5a:      	lea	r9, [rdx + rax]
      5e:      	add	rax, rcx
      61:      	cmp	rdx, rax
      64:      	setb	al
      67:      	cmp	rcx, r9
      6a:      	setb	r9b
      6e:      	test	al, r9b
      71:      	je	0x10a <mag_normalizex_Quatf_independent+0x10a>
      77:      	xor	eax, eax
      79:      	sub	r8, rax
      7c:      	shl	rax, 0x4
      80:      	vmovups	xmm0, xmmword ptr [rcx + rax]
      85:      	vmulps	xmm1, xmm0, xmm0
      89:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      8e:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      93:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      97:      	vaddss	xmm1, xmm1, xmm4
      9b:      	vaddss	xmm1, xmm1, xmm3
      9f:      	vaddss	xmm1, xmm1, xmm2
      a3:      	vsqrtss	xmm1, xmm1, xmm1
      a7:      	vbroadcastss	xmm1, xmm1
      ac:      	vdivps	xmm0, xmm0, xmm1
      b0:      	vmovups	xmmword ptr [rdx + rax], xmm0
      b5:      	add	rax, 0x10
      b9:      	dec	r8
      bc:      	jne	0x80 <mag_normalizex_Quatf_independent+0x80>
      be:      	vmovaps	xmm6, xmmword ptr [rsp]
      c3:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      c9:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      cf:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      d5:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      db:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      e1:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      e7:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
      ed:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
      f6:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
      ff:      	add	rsp, 0xa8
     106:      	vzeroupper
     109:      	ret
     10a:      	mov	rax, r8
     10d:      	and	rax, -0x8
     111:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x11a <mag_normalizex_Quatf_independent+0x11a>
		0000000000000116:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     11a:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x123 <mag_normalizex_Quatf_independent+0x123>
		000000000000011f:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     123:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x12c <mag_normalizex_Quatf_independent+0x12c>
		0000000000000128:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     12c:      	xor	r9d, r9d
     12f:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x138 <mag_normalizex_Quatf_independent+0x138>
		0000000000000134:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     138:      	mov	r10, rax
     13b:      	nop	dword ptr [rax + rax]
     140:      	vmovups	ymm4, ymmword ptr [rcx + r9]
     146:      	vmovups	ymm7, ymmword ptr [rcx + r9 + 0x20]
     14d:      	vmovups	ymm6, ymmword ptr [rcx + r9 + 0x40]
     154:      	vmovups	ymm8, ymmword ptr [rcx + r9 + 0x60]
     15b:      	vpermps	ymm5, ymm0, ymm8
     160:      	vpermps	ymm9, ymm0, ymm6
     165:      	vblendps	ymm5, ymm9, ymm5, 0xc0  # ymm5 = ymm9[0,1,2,3,4,5],ymm5[6,7]
     16b:      	vmovups	xmm9, xmmword ptr [rcx + r9]
     171:      	vmovups	xmm10, xmmword ptr [rcx + r9 + 0x10]
     178:      	vmovups	xmm11, xmmword ptr [rcx + r9 + 0x20]
     17f:      	vunpcklps	xmm12, xmm9, xmm10 # xmm12 = xmm9[0],xmm10[0],xmm9[1],xmm10[1]
     184:      	vpermps	ymm13, ymm0, ymm7
     189:      	vblendps	xmm12, xmm13, xmm12, 0x3 # xmm12 = xmm12[0,1],xmm13[2,3]
     18f:      	vblendps	ymm5, ymm12, ymm5, 0xf0 # ymm5 = ymm12[0,1,2,3],ymm5[4,5,6,7]
     195:      	vpermps	ymm12, ymm1, ymm8
     19a:      	vpermps	ymm13, ymm1, ymm6
     19f:      	vblendps	ymm12, ymm13, ymm12, 0xc0 # ymm12 = ymm13[0,1,2,3,4,5],ymm12[6,7]
     1a5:      	vmovups	xmm13, xmmword ptr [rcx + r9 + 0x30]
     1ac:      	vunpcklps	xmm14, xmm11, xmm13 # xmm14 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     1b1:      	vpermps	ymm15, ymm1, ymm4
     1b6:      	vblendps	xmm14, xmm14, xmm15, 0x3 # xmm14 = xmm15[0,1],xmm14[2,3]
     1bc:      	vblendps	ymm12, ymm14, ymm12, 0xf0 # ymm12 = ymm14[0,1,2,3],ymm12[4,5,6,7]
     1c2:      	vpermps	ymm14, ymm2, ymm8
     1c7:      	vpermps	ymm15, ymm2, ymm6
     1cc:      	vblendps	ymm14, ymm15, ymm14, 0xc0 # ymm14 = ymm15[0,1,2,3,4,5],ymm14[6,7]
     1d2:      	vunpckhps	xmm9, xmm9, xmm10 # xmm9 = xmm9[2],xmm10[2],xmm9[3],xmm10[3]
     1d7:      	vpermps	ymm7, ymm2, ymm7
     1dc:      	vblendps	xmm7, xmm7, xmm9, 0x3   # xmm7 = xmm9[0,1],xmm7[2,3]
     1e2:      	vblendps	ymm7, ymm7, ymm14, 0xf0 # ymm7 = ymm7[0,1,2,3],ymm14[4,5,6,7]
     1e8:      	vpermps	ymm8, ymm3, ymm8
     1ed:      	vpermps	ymm6, ymm3, ymm6
     1f2:      	vblendps	ymm6, ymm6, ymm8, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm8[6,7]
     1f8:      	vunpckhps	xmm8, xmm11, xmm13 # xmm8 = xmm11[2],xmm13[2],xmm11[3],xmm13[3]
     1fd:      	vpermps	ymm4, ymm3, ymm4
     202:      	vblendps	xmm4, xmm8, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm8[2,3]
     208:      	vblendps	ymm4, ymm4, ymm6, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm6[4,5,6,7]
     20e:      	vmulps	ymm6, ymm5, ymm5
     212:      	vmulps	ymm8, ymm12, ymm12
     217:      	vaddps	ymm6, ymm8, ymm6
     21b:      	vmulps	ymm8, ymm7, ymm7
     21f:      	vaddps	ymm6, ymm8, ymm6
     223:      	vmulps	ymm8, ymm4, ymm4
     227:      	vaddps	ymm6, ymm8, ymm6
     22b:      	vsqrtps	ymm6, ymm6
     22f:      	vdivps	ymm5, ymm5, ymm6
     233:      	vdivps	ymm8, ymm12, ymm6
     237:      	vdivps	ymm7, ymm7, ymm6
     23b:      	vdivps	ymm4, ymm4, ymm6
     23f:      	vunpcklps	xmm6, xmm7, xmm4 # xmm6 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     243:      	vpermpd	ymm6, ymm6, 0x60        # ymm6 = ymm6[0,0,2,1]
     249:      	vunpcklps	xmm9, xmm5, xmm8 # xmm9 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
     24e:      	vpermpd	ymm9, ymm9, 0xd4        # ymm9 = ymm9[0,1,1,3]
     254:      	vblendps	ymm6, ymm9, ymm6, 0xcc  # ymm6 = ymm9[0,1],ymm6[2,3],ymm9[4,5],ymm6[6,7]
     25a:      	vunpckhps	xmm9, xmm7, xmm4 # xmm9 = xmm7[2],xmm4[2],xmm7[3],xmm4[3]
     25e:      	vpermpd	ymm9, ymm9, 0x60        # ymm9 = ymm9[0,0,2,1]
     264:      	vunpckhps	xmm10, xmm5, xmm8 # xmm10 = xmm5[2],xmm8[2],xmm5[3],xmm8[3]
     269:      	vpermpd	ymm10, ymm10, 0xd4      # ymm10 = ymm10[0,1,1,3]
     26f:      	vblendps	ymm9, ymm10, ymm9, 0xcc # ymm9 = ymm10[0,1],ymm9[2,3],ymm10[4,5],ymm9[6,7]
     275:      	vunpckhps	ymm10, ymm7, ymm4 # ymm10 = ymm7[2],ymm4[2],ymm7[3],ymm4[3],ymm7[6],ymm4[6],ymm7[7],ymm4[7]
     279:      	vpermpd	ymm10, ymm10, 0xe8      # ymm10 = ymm10[0,2,2,3]
     27f:      	vunpckhps	ymm11, ymm5, ymm8 # ymm11 = ymm5[2],ymm8[2],ymm5[3],ymm8[3],ymm5[6],ymm8[6],ymm5[7],ymm8[7]
     284:      	vpermpd	ymm11, ymm11, 0xf6      # ymm11 = ymm11[2,1,3,3]
     28a:      	vblendps	ymm10, ymm11, ymm10, 0xcc # ymm10 = ymm11[0,1],ymm10[2,3],ymm11[4,5],ymm10[6,7]
     290:      	vunpcklps	ymm4, ymm7, ymm4 # ymm4 = ymm7[0],ymm4[0],ymm7[1],ymm4[1],ymm7[4],ymm4[4],ymm7[5],ymm4[5]
     294:      	vpermpd	ymm4, ymm4, 0xe8        # ymm4 = ymm4[0,2,2,3]
     29a:      	vunpcklps	ymm5, ymm5, ymm8 # ymm5 = ymm5[0],ymm8[0],ymm5[1],ymm8[1],ymm5[4],ymm8[4],ymm5[5],ymm8[5]
     29f:      	vpermpd	ymm5, ymm5, 0xf6        # ymm5 = ymm5[2,1,3,3]
     2a5:      	vblendps	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
     2ab:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm4
     2b2:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm10
     2b9:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm9
     2c0:      	vmovups	ymmword ptr [rdx + r9], ymm6
     2c6:      	sub	r9, -0x80
     2ca:      	add	r10, -0x8
     2ce:      	jne	0x140 <mag_normalizex_Quatf_independent+0x140>
     2d4:      	cmp	r8, rax
     2d7:      	je	0xbe <mag_normalizex_Quatf_independent+0xbe>
     2dd:      	jmp	0x79 <mag_normalizex_Quatf_independent+0x79>

0000000000000000 <dex_hamilton_Quatf8_independent>:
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
      39:      	je	0x11f <dex_hamilton_Quatf8_independent+0x11f>
      3f:      	mov	eax, 0x60
      44:      	nop	word ptr cs:[rax + rax]
      50:      	vmovaps	ymm0, ymmword ptr [rcx + 2*rax]
      55:      	vmovaps	ymm1, ymmword ptr [rcx + 2*rax - 0xc0]
      5e:      	vmovaps	ymm2, ymmword ptr [rcx + 2*rax - 0xa0]
      67:      	vmovaps	ymm3, ymmword ptr [rcx + 2*rax - 0x80]
      6d:      	vmovaps	ymm4, ymmword ptr [rcx + 2*rax - 0x60]
      73:      	vmulps	ymm5, ymm2, ymm0
      77:      	vmovaps	ymm6, ymmword ptr [rcx + 2*rax - 0x20]
      7d:      	vmulps	ymm7, ymm3, ymm6
      81:      	vmovaps	ymm8, ymmword ptr [rcx + 2*rax - 0x40]
      87:      	vmulps	ymm9, ymm8, ymm4
      8b:      	vmovaps	ymm10, ymmword ptr [rcx + 2*rax + 0x20]
      91:      	vmulps	ymm11, ymm10, ymm1
      95:      	vaddps	ymm9, ymm9, ymm11
      9a:      	vaddps	ymm7, ymm9, ymm7
      9e:      	vsubps	ymm5, ymm7, ymm5
      a2:      	vmulps	ymm7, ymm0, ymm1
      a6:      	vmulps	ymm9, ymm6, ymm4
      aa:      	vmulps	ymm11, ymm8, ymm3
      ae:      	vmulps	ymm12, ymm10, ymm2
      b2:      	vsubps	ymm11, ymm12, ymm11
      b7:      	vaddps	ymm9, ymm9, ymm11
      bc:      	vaddps	ymm7, ymm9, ymm7
      c0:      	vmulps	ymm9, ymm0, ymm4
      c4:      	vmulps	ymm11, ymm6, ymm1
      c8:      	vmulps	ymm12, ymm8, ymm2
      cc:      	vmulps	ymm13, ymm10, ymm3
      d0:      	vaddps	ymm12, ymm12, ymm13
      d5:      	vsubps	ymm11, ymm12, ymm11
      da:      	vaddps	ymm9, ymm9, ymm11
      df:      	vmulps	ymm0, ymm0, ymm3
      e3:      	vmulps	ymm2, ymm2, ymm6
      e7:      	vmulps	ymm1, ymm8, ymm1
      eb:      	vmulps	ymm3, ymm10, ymm4
      ef:      	vsubps	ymm1, ymm3, ymm1
      f3:      	vsubps	ymm1, ymm1, ymm2
      f7:      	vsubps	ymm0, ymm1, ymm0
      fb:      	vmovaps	ymmword ptr [rdx + rax - 0x60], ymm5
     101:      	vmovaps	ymmword ptr [rdx + rax - 0x40], ymm7
     107:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm9
     10d:      	vmovaps	ymmword ptr [rdx + rax], ymm0
     112:      	sub	rax, -0x80
     116:      	dec	r8
     119:      	jne	0x50 <dex_hamilton_Quatf8_independent+0x50>
     11f:      	vmovaps	xmm6, xmmword ptr [rsp]
     124:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     12a:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     130:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     136:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     13c:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     142:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     148:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     14e:      	add	rsp, 0x88
     155:      	vzeroupper
     158:      	ret

0000000000000000 <mag_hamilton_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbp
       b:      	push	rbx
       c:      	sub	rsp, 0x168
      13:      	vmovaps	xmmword ptr [rsp + 0x150], xmm15
      1c:      	vmovaps	xmmword ptr [rsp + 0x140], xmm14
      25:      	vmovaps	xmmword ptr [rsp + 0x130], xmm13
      2e:      	vmovaps	xmmword ptr [rsp + 0x120], xmm12
      37:      	vmovaps	xmmword ptr [rsp + 0x110], xmm11
      40:      	vmovaps	xmmword ptr [rsp + 0x100], xmm10
      49:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm9
      52:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm8
      5b:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm7
      64:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm6
      6d:      	test	r8, r8
      70:      	je	0x659 <mag_hamilton_Quatf8_independent+0x659>
      76:      	cmp	r8, 0x8
      7a:      	jb	0xa6 <mag_hamilton_Quatf8_independent+0xa6>
      7c:      	mov	rax, r8
      7f:      	shl	rax, 0x7
      83:      	add	rax, rdx
      86:      	mov	r9, r8
      89:      	shl	r9, 0x8
      8d:      	add	r9, rcx
      90:      	cmp	rdx, r9
      93:      	setb	r9b
      97:      	cmp	rcx, rax
      9a:      	setb	al
      9d:      	test	r9b, al
      a0:      	je	0x6ca <mag_hamilton_Quatf8_independent+0x6ca>
      a6:      	mov	qword ptr [rsp + 0x30], 0x0
      af:      	mov	r9, qword ptr [rsp + 0x30]
      b4:      	mov	rax, r9
      b7:      	shl	rax, 0x8
      bb:      	add	rcx, rax
      be:      	sub	r8, r9
      c1:      	shl	r9, 0x7
      c5:      	add	rdx, r9
      c8:      	mov	eax, 0x70
      cd:      	vxorps	xmm0, xmm0, xmm0
      d1:      	nop	word ptr cs:[rax + rax]
      e0:      	vmovups	xmm1, xmmword ptr [rcx + 2*rax - 0xe0]
      e9:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0xdc]
      f2:      	vmovsd	xmm3, qword ptr [rcx + 2*rax - 0x60]
      f8:      	vmovsd	xmm4, qword ptr [rcx + 2*rax - 0x5c]
      fe:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     102:      	vmulss	xmm5, xmm2, xmm5
     106:      	vmulss	xmm6, xmm3, dword ptr [rcx + 2*rax - 0xd8]
     10f:      	vinsertps	xmm5, xmm5, xmm6, 0x1c # xmm5 = xmm5[0],xmm6[0],zero,zero
     115:      	vmulss	xmm6, xmm2, xmm3
     119:      	vmulss	xmm7, xmm1, xmm4
     11d:      	vinsertps	xmm5, xmm5, xmm7, 0x20 # xmm5 = xmm5[0,1],xmm7[0],xmm5[3]
     123:      	vshufps	xmm7, xmm1, xmm1, 0xe2  # xmm7 = xmm1[2,0,2,3]
     128:      	vmulps	xmm7, xmm7, xmm4
     12c:      	vinsertps	xmm6, xmm7, xmm6, 0x20 # xmm6 = xmm7[0,1],xmm6[0],xmm7[3]
     132:      	vsubps	xmm5, xmm6, xmm5
     136:      	vmovddup	xmm6, qword ptr [rcx + 2*rax - 0x58] # xmm6 = mem[0,0]
     13c:      	vmulps	xmm7, xmm6, xmm1
     140:      	vmulss	xmm8, xmm1, xmm3
     144:      	vaddss	xmm8, xmm8, xmm0
     148:      	vmulss	xmm2, xmm2, xmm4
     14c:      	vshufps	xmm4, xmm1, xmm6, 0xdf  # xmm4 = xmm1[3,3],xmm6[1,3]
     151:      	vblendps	xmm3, xmm1, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm1[2,3]
     157:      	vmulps	xmm3, xmm4, xmm3
     15b:      	vaddss	xmm2, xmm8, xmm2
     15f:      	vbroadcastss	xmm2, xmm2
     164:      	vblendps	xmm2, xmm3, xmm2, 0x8   # xmm2 = xmm3[0,1,2],xmm2[3]
     16a:      	vshufps	xmm1, xmm1, xmm1, 0xb4  # xmm1 = xmm1[0,1,3,2]
     16f:      	vshufps	xmm3, xmm6, xmm6, 0x5   # xmm3 = xmm6[1,1,0,0]
     174:      	vmulps	xmm1, xmm1, xmm3
     178:      	vaddps	xmm1, xmm2, xmm1
     17c:      	vaddps	xmm2, xmm5, xmm1
     180:      	vsubps	xmm1, xmm7, xmm1
     184:      	vblendps	xmm1, xmm2, xmm1, 0x8   # xmm1 = xmm2[0,1,2],xmm1[3]
     18a:      	vmovups	xmmword ptr [rdx + rax - 0x70], xmm1
     190:      	vmovups	xmm1, xmmword ptr [rcx + 2*rax - 0xd0]
     199:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0xcc]
     1a2:      	vmovsd	xmm3, qword ptr [rcx + 2*rax - 0x50]
     1a8:      	vmovsd	xmm4, qword ptr [rcx + 2*rax - 0x4c]
     1ae:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     1b2:      	vmulss	xmm6, xmm3, dword ptr [rcx + 2*rax - 0xc8]
     1bb:      	vmulss	xmm5, xmm2, xmm5
     1bf:      	vinsertps	xmm5, xmm5, xmm6, 0x1c # xmm5 = xmm5[0],xmm6[0],zero,zero
     1c5:      	vmulss	xmm6, xmm2, xmm3
     1c9:      	vmulss	xmm7, xmm1, xmm4
     1cd:      	vinsertps	xmm5, xmm5, xmm7, 0x20 # xmm5 = xmm5[0,1],xmm7[0],xmm5[3]
     1d3:      	vshufps	xmm7, xmm1, xmm1, 0xe2  # xmm7 = xmm1[2,0,2,3]
     1d8:      	vmulps	xmm7, xmm7, xmm4
     1dc:      	vinsertps	xmm6, xmm7, xmm6, 0x20 # xmm6 = xmm7[0,1],xmm6[0],xmm7[3]
     1e2:      	vsubps	xmm5, xmm6, xmm5
     1e6:      	vmovddup	xmm6, qword ptr [rcx + 2*rax - 0x48] # xmm6 = mem[0,0]
     1ec:      	vmulps	xmm7, xmm6, xmm1
     1f0:      	vmulss	xmm8, xmm1, xmm3
     1f4:      	vaddss	xmm8, xmm8, xmm0
     1f8:      	vmulss	xmm2, xmm2, xmm4
     1fc:      	vshufps	xmm4, xmm1, xmm6, 0xdf  # xmm4 = xmm1[3,3],xmm6[1,3]
     201:      	vblendps	xmm3, xmm1, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm1[2,3]
     207:      	vmulps	xmm3, xmm4, xmm3
     20b:      	vaddss	xmm2, xmm8, xmm2
     20f:      	vbroadcastss	xmm2, xmm2
     214:      	vblendps	xmm2, xmm3, xmm2, 0x8   # xmm2 = xmm3[0,1,2],xmm2[3]
     21a:      	vshufps	xmm1, xmm1, xmm1, 0xb4  # xmm1 = xmm1[0,1,3,2]
     21f:      	vshufps	xmm3, xmm6, xmm6, 0x5   # xmm3 = xmm6[1,1,0,0]
     224:      	vmulps	xmm1, xmm1, xmm3
     228:      	vaddps	xmm1, xmm2, xmm1
     22c:      	vaddps	xmm2, xmm5, xmm1
     230:      	vsubps	xmm1, xmm7, xmm1
     234:      	vblendps	xmm1, xmm2, xmm1, 0x8   # xmm1 = xmm2[0,1,2],xmm1[3]
     23a:      	vmovups	xmmword ptr [rdx + rax - 0x60], xmm1
     240:      	vmovups	xmm1, xmmword ptr [rcx + 2*rax - 0xc0]
     249:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0xbc]
     252:      	vmovsd	xmm3, qword ptr [rcx + 2*rax - 0x40]
     258:      	vmovsd	xmm4, qword ptr [rcx + 2*rax - 0x3c]
     25e:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     262:      	vmulss	xmm5, xmm2, xmm5
     266:      	vmulss	xmm6, xmm3, dword ptr [rcx + 2*rax - 0xb8]
     26f:      	vinsertps	xmm5, xmm5, xmm6, 0x1c # xmm5 = xmm5[0],xmm6[0],zero,zero
     275:      	vmulss	xmm6, xmm2, xmm3
     279:      	vmulss	xmm7, xmm1, xmm4
     27d:      	vinsertps	xmm5, xmm5, xmm7, 0x20 # xmm5 = xmm5[0,1],xmm7[0],xmm5[3]
     283:      	vshufps	xmm7, xmm1, xmm1, 0xe2  # xmm7 = xmm1[2,0,2,3]
     288:      	vmulps	xmm7, xmm7, xmm4
     28c:      	vinsertps	xmm6, xmm7, xmm6, 0x20 # xmm6 = xmm7[0,1],xmm6[0],xmm7[3]
     292:      	vsubps	xmm5, xmm6, xmm5
     296:      	vmovddup	xmm6, qword ptr [rcx + 2*rax - 0x38] # xmm6 = mem[0,0]
     29c:      	vmulps	xmm7, xmm6, xmm1
     2a0:      	vmulss	xmm8, xmm1, xmm3
     2a4:      	vaddss	xmm8, xmm8, xmm0
     2a8:      	vmulss	xmm2, xmm2, xmm4
     2ac:      	vshufps	xmm4, xmm1, xmm6, 0xdf  # xmm4 = xmm1[3,3],xmm6[1,3]
     2b1:      	vblendps	xmm3, xmm1, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm1[2,3]
     2b7:      	vmulps	xmm3, xmm4, xmm3
     2bb:      	vaddss	xmm2, xmm8, xmm2
     2bf:      	vbroadcastss	xmm2, xmm2
     2c4:      	vblendps	xmm2, xmm3, xmm2, 0x8   # xmm2 = xmm3[0,1,2],xmm2[3]
     2ca:      	vshufps	xmm1, xmm1, xmm1, 0xb4  # xmm1 = xmm1[0,1,3,2]
     2cf:      	vshufps	xmm3, xmm6, xmm6, 0x5   # xmm3 = xmm6[1,1,0,0]
     2d4:      	vmulps	xmm1, xmm1, xmm3
     2d8:      	vaddps	xmm1, xmm2, xmm1
     2dc:      	vaddps	xmm2, xmm5, xmm1
     2e0:      	vsubps	xmm1, xmm7, xmm1
     2e4:      	vblendps	xmm1, xmm2, xmm1, 0x8   # xmm1 = xmm2[0,1,2],xmm1[3]
     2ea:      	vmovups	xmmword ptr [rdx + rax - 0x50], xmm1
     2f0:      	vmovups	xmm1, xmmword ptr [rcx + 2*rax - 0xb0]
     2f9:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0xac]
     302:      	vmovsd	xmm3, qword ptr [rcx + 2*rax - 0x30]
     308:      	vmovsd	xmm4, qword ptr [rcx + 2*rax - 0x2c]
     30e:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     312:      	vmulss	xmm5, xmm2, xmm5
     316:      	vmulss	xmm6, xmm3, dword ptr [rcx + 2*rax - 0xa8]
     31f:      	vinsertps	xmm5, xmm5, xmm6, 0x1c # xmm5 = xmm5[0],xmm6[0],zero,zero
     325:      	vmulss	xmm6, xmm2, xmm3
     329:      	vmulss	xmm7, xmm1, xmm4
     32d:      	vinsertps	xmm5, xmm5, xmm7, 0x20 # xmm5 = xmm5[0,1],xmm7[0],xmm5[3]
     333:      	vshufps	xmm7, xmm1, xmm1, 0xe2  # xmm7 = xmm1[2,0,2,3]
     338:      	vmulps	xmm7, xmm7, xmm4
     33c:      	vinsertps	xmm6, xmm7, xmm6, 0x20 # xmm6 = xmm7[0,1],xmm6[0],xmm7[3]
     342:      	vsubps	xmm5, xmm6, xmm5
     346:      	vmovddup	xmm6, qword ptr [rcx + 2*rax - 0x28] # xmm6 = mem[0,0]
     34c:      	vmulps	xmm7, xmm6, xmm1
     350:      	vmulss	xmm8, xmm1, xmm3
     354:      	vaddss	xmm8, xmm8, xmm0
     358:      	vmulss	xmm2, xmm2, xmm4
     35c:      	vshufps	xmm4, xmm1, xmm6, 0xdf  # xmm4 = xmm1[3,3],xmm6[1,3]
     361:      	vblendps	xmm3, xmm1, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm1[2,3]
     367:      	vmulps	xmm3, xmm4, xmm3
     36b:      	vaddss	xmm2, xmm8, xmm2
     36f:      	vbroadcastss	xmm2, xmm2
     374:      	vblendps	xmm2, xmm3, xmm2, 0x8   # xmm2 = xmm3[0,1,2],xmm2[3]
     37a:      	vshufps	xmm1, xmm1, xmm1, 0xb4  # xmm1 = xmm1[0,1,3,2]
     37f:      	vshufps	xmm3, xmm6, xmm6, 0x5   # xmm3 = xmm6[1,1,0,0]
     384:      	vmulps	xmm1, xmm1, xmm3
     388:      	vaddps	xmm1, xmm2, xmm1
     38c:      	vaddps	xmm2, xmm5, xmm1
     390:      	vsubps	xmm1, xmm7, xmm1
     394:      	vblendps	xmm1, xmm2, xmm1, 0x8   # xmm1 = xmm2[0,1,2],xmm1[3]
     39a:      	vmovups	xmmword ptr [rdx + rax - 0x40], xmm1
     3a0:      	vmovups	xmm1, xmmword ptr [rcx + 2*rax - 0xa0]
     3a9:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0x9c]
     3b2:      	vmovsd	xmm3, qword ptr [rcx + 2*rax - 0x20]
     3b8:      	vmovsd	xmm4, qword ptr [rcx + 2*rax - 0x1c]
     3be:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     3c2:      	vmulss	xmm5, xmm2, xmm5
     3c6:      	vmulss	xmm6, xmm3, dword ptr [rcx + 2*rax - 0x98]
     3cf:      	vinsertps	xmm5, xmm5, xmm6, 0x1c # xmm5 = xmm5[0],xmm6[0],zero,zero
     3d5:      	vmulss	xmm6, xmm2, xmm3
     3d9:      	vmulss	xmm7, xmm1, xmm4
     3dd:      	vinsertps	xmm5, xmm5, xmm7, 0x20 # xmm5 = xmm5[0,1],xmm7[0],xmm5[3]
     3e3:      	vshufps	xmm7, xmm1, xmm1, 0xe2  # xmm7 = xmm1[2,0,2,3]
     3e8:      	vmulps	xmm7, xmm7, xmm4
     3ec:      	vinsertps	xmm6, xmm7, xmm6, 0x20 # xmm6 = xmm7[0,1],xmm6[0],xmm7[3]
     3f2:      	vsubps	xmm5, xmm6, xmm5
     3f6:      	vmovddup	xmm6, qword ptr [rcx + 2*rax - 0x18] # xmm6 = mem[0,0]
     3fc:      	vmulps	xmm7, xmm6, xmm1
     400:      	vmulss	xmm8, xmm1, xmm3
     404:      	vaddss	xmm8, xmm8, xmm0
     408:      	vmulss	xmm2, xmm2, xmm4
     40c:      	vshufps	xmm4, xmm1, xmm6, 0xdf  # xmm4 = xmm1[3,3],xmm6[1,3]
     411:      	vblendps	xmm3, xmm1, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm1[2,3]
     417:      	vmulps	xmm3, xmm4, xmm3
     41b:      	vaddss	xmm2, xmm8, xmm2
     41f:      	vbroadcastss	xmm2, xmm2
     424:      	vblendps	xmm2, xmm3, xmm2, 0x8   # xmm2 = xmm3[0,1,2],xmm2[3]
     42a:      	vshufps	xmm1, xmm1, xmm1, 0xb4  # xmm1 = xmm1[0,1,3,2]
     42f:      	vshufps	xmm3, xmm6, xmm6, 0x5   # xmm3 = xmm6[1,1,0,0]
     434:      	vmulps	xmm1, xmm1, xmm3
     438:      	vaddps	xmm1, xmm2, xmm1
     43c:      	vaddps	xmm2, xmm5, xmm1
     440:      	vsubps	xmm1, xmm7, xmm1
     444:      	vblendps	xmm1, xmm2, xmm1, 0x8   # xmm1 = xmm2[0,1,2],xmm1[3]
     44a:      	vmovups	xmmword ptr [rdx + rax - 0x30], xmm1
     450:      	vmovups	xmm1, xmmword ptr [rcx + 2*rax - 0x90]
     459:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0x8c]
     462:      	vmovsd	xmm3, qword ptr [rcx + 2*rax - 0x10]
     468:      	vmovsd	xmm4, qword ptr [rcx + 2*rax - 0xc]
     46e:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     472:      	vmulss	xmm6, xmm3, dword ptr [rcx + 2*rax - 0x88]
     47b:      	vmulss	xmm5, xmm2, xmm5
     47f:      	vinsertps	xmm5, xmm5, xmm6, 0x1c # xmm5 = xmm5[0],xmm6[0],zero,zero
     485:      	vmulss	xmm6, xmm2, xmm3
     489:      	vmulss	xmm7, xmm1, xmm4
     48d:      	vinsertps	xmm5, xmm5, xmm7, 0x20 # xmm5 = xmm5[0,1],xmm7[0],xmm5[3]
     493:      	vshufps	xmm7, xmm1, xmm1, 0xe2  # xmm7 = xmm1[2,0,2,3]
     498:      	vmulps	xmm7, xmm7, xmm4
     49c:      	vinsertps	xmm6, xmm7, xmm6, 0x20 # xmm6 = xmm7[0,1],xmm6[0],xmm7[3]
     4a2:      	vsubps	xmm5, xmm6, xmm5
     4a6:      	vmovddup	xmm6, qword ptr [rcx + 2*rax - 0x8] # xmm6 = mem[0,0]
     4ac:      	vmulps	xmm7, xmm6, xmm1
     4b0:      	vmulss	xmm8, xmm1, xmm3
     4b4:      	vaddss	xmm8, xmm8, xmm0
     4b8:      	vmulss	xmm2, xmm2, xmm4
     4bc:      	vshufps	xmm4, xmm1, xmm6, 0xdf  # xmm4 = xmm1[3,3],xmm6[1,3]
     4c1:      	vblendps	xmm3, xmm1, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm1[2,3]
     4c7:      	vmulps	xmm3, xmm4, xmm3
     4cb:      	vaddss	xmm2, xmm8, xmm2
     4cf:      	vbroadcastss	xmm2, xmm2
     4d4:      	vblendps	xmm2, xmm3, xmm2, 0x8   # xmm2 = xmm3[0,1,2],xmm2[3]
     4da:      	vshufps	xmm1, xmm1, xmm1, 0xb4  # xmm1 = xmm1[0,1,3,2]
     4df:      	vshufps	xmm3, xmm6, xmm6, 0x5   # xmm3 = xmm6[1,1,0,0]
     4e4:      	vmulps	xmm1, xmm1, xmm3
     4e8:      	vaddps	xmm1, xmm2, xmm1
     4ec:      	vaddps	xmm2, xmm5, xmm1
     4f0:      	vsubps	xmm1, xmm7, xmm1
     4f4:      	vblendps	xmm1, xmm2, xmm1, 0x8   # xmm1 = xmm2[0,1,2],xmm1[3]
     4fa:      	vmovups	xmmword ptr [rdx + rax - 0x20], xmm1
     500:      	vmovups	xmm1, xmmword ptr [rcx + 2*rax - 0x80]
     506:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0x7c]
     50c:      	vmovsd	xmm3, qword ptr [rcx + 2*rax]
     511:      	vmovsd	xmm4, qword ptr [rcx + 2*rax + 0x4]
     517:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     51b:      	vmulss	xmm5, xmm2, xmm5
     51f:      	vmulss	xmm6, xmm3, dword ptr [rcx + 2*rax - 0x78]
     525:      	vinsertps	xmm5, xmm5, xmm6, 0x1c # xmm5 = xmm5[0],xmm6[0],zero,zero
     52b:      	vmulss	xmm6, xmm2, xmm3
     52f:      	vmulss	xmm7, xmm1, xmm4
     533:      	vinsertps	xmm5, xmm5, xmm7, 0x20 # xmm5 = xmm5[0,1],xmm7[0],xmm5[3]
     539:      	vshufps	xmm7, xmm1, xmm1, 0xe2  # xmm7 = xmm1[2,0,2,3]
     53e:      	vmulps	xmm7, xmm7, xmm4
     542:      	vinsertps	xmm6, xmm7, xmm6, 0x20 # xmm6 = xmm7[0,1],xmm6[0],xmm7[3]
     548:      	vsubps	xmm5, xmm6, xmm5
     54c:      	vmovddup	xmm6, qword ptr [rcx + 2*rax + 0x8] # xmm6 = mem[0,0]
     552:      	vmulps	xmm7, xmm6, xmm1
     556:      	vmulss	xmm8, xmm1, xmm3
     55a:      	vaddss	xmm8, xmm8, xmm0
     55e:      	vmulss	xmm2, xmm2, xmm4
     562:      	vshufps	xmm4, xmm1, xmm6, 0xdf  # xmm4 = xmm1[3,3],xmm6[1,3]
     567:      	vblendps	xmm3, xmm1, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm1[2,3]
     56d:      	vmulps	xmm3, xmm4, xmm3
     571:      	vaddss	xmm2, xmm8, xmm2
     575:      	vbroadcastss	xmm2, xmm2
     57a:      	vblendps	xmm2, xmm3, xmm2, 0x8   # xmm2 = xmm3[0,1,2],xmm2[3]
     580:      	vshufps	xmm1, xmm1, xmm1, 0xb4  # xmm1 = xmm1[0,1,3,2]
     585:      	vshufps	xmm3, xmm6, xmm6, 0x5   # xmm3 = xmm6[1,1,0,0]
     58a:      	vmulps	xmm1, xmm1, xmm3
     58e:      	vaddps	xmm1, xmm2, xmm1
     592:      	vaddps	xmm2, xmm5, xmm1
     596:      	vsubps	xmm1, xmm7, xmm1
     59a:      	vblendps	xmm1, xmm2, xmm1, 0x8   # xmm1 = xmm2[0,1,2],xmm1[3]
     5a0:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm1
     5a6:      	vmovups	xmm1, xmmword ptr [rcx + 2*rax - 0x70]
     5ac:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0x6c]
     5b2:      	vmovsd	xmm3, qword ptr [rcx + 2*rax + 0x10]
     5b8:      	vmovsd	xmm4, qword ptr [rcx + 2*rax + 0x14]
     5be:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     5c2:      	vmulss	xmm5, xmm2, xmm5
     5c6:      	vmulss	xmm6, xmm3, dword ptr [rcx + 2*rax - 0x68]
     5cc:      	vinsertps	xmm5, xmm5, xmm6, 0x1c # xmm5 = xmm5[0],xmm6[0],zero,zero
     5d2:      	vmulss	xmm6, xmm2, xmm3
     5d6:      	vmulss	xmm7, xmm1, xmm4
     5da:      	vinsertps	xmm5, xmm5, xmm7, 0x20 # xmm5 = xmm5[0,1],xmm7[0],xmm5[3]
     5e0:      	vshufps	xmm7, xmm1, xmm1, 0xe2  # xmm7 = xmm1[2,0,2,3]
     5e5:      	vmulps	xmm7, xmm7, xmm4
     5e9:      	vinsertps	xmm6, xmm7, xmm6, 0x20 # xmm6 = xmm7[0,1],xmm6[0],xmm7[3]
     5ef:      	vsubps	xmm5, xmm6, xmm5
     5f3:      	vmovddup	xmm6, qword ptr [rcx + 2*rax + 0x18] # xmm6 = mem[0,0]
     5f9:      	vmulps	xmm7, xmm6, xmm1
     5fd:      	vmulss	xmm8, xmm1, xmm3
     601:      	vaddss	xmm8, xmm8, xmm0
     605:      	vmulss	xmm2, xmm2, xmm4
     609:      	vshufps	xmm4, xmm1, xmm6, 0xdf  # xmm4 = xmm1[3,3],xmm6[1,3]
     60e:      	vblendps	xmm3, xmm1, xmm3, 0x3   # xmm3 = xmm3[0,1],xmm1[2,3]
     614:      	vmulps	xmm3, xmm4, xmm3
     618:      	vaddss	xmm2, xmm8, xmm2
     61c:      	vbroadcastss	xmm2, xmm2
     621:      	vblendps	xmm2, xmm3, xmm2, 0x8   # xmm2 = xmm3[0,1,2],xmm2[3]
     627:      	vshufps	xmm1, xmm1, xmm1, 0xb4  # xmm1 = xmm1[0,1,3,2]
     62c:      	vshufps	xmm3, xmm6, xmm6, 0x5   # xmm3 = xmm6[1,1,0,0]
     631:      	vmulps	xmm1, xmm1, xmm3
     635:      	vaddps	xmm1, xmm2, xmm1
     639:      	vaddps	xmm2, xmm5, xmm1
     63d:      	vsubps	xmm1, xmm7, xmm1
     641:      	vblendps	xmm1, xmm2, xmm1, 0x8   # xmm1 = xmm2[0,1,2],xmm1[3]
     647:      	vmovups	xmmword ptr [rdx + rax], xmm1
     64c:      	sub	rax, -0x80
     650:      	dec	r8
     653:      	jne	0xe0 <mag_hamilton_Quatf8_independent+0xe0>
     659:      	vmovaps	xmm6, xmmword ptr [rsp + 0xc0]
     662:      	vmovaps	xmm7, xmmword ptr [rsp + 0xd0]
     66b:      	vmovaps	xmm8, xmmword ptr [rsp + 0xe0]
     674:      	vmovaps	xmm9, xmmword ptr [rsp + 0xf0]
     67d:      	vmovaps	xmm10, xmmword ptr [rsp + 0x100]
     686:      	vmovaps	xmm11, xmmword ptr [rsp + 0x110]
     68f:      	vmovaps	xmm12, xmmword ptr [rsp + 0x120]
     698:      	vmovaps	xmm13, xmmword ptr [rsp + 0x130]
     6a1:      	vmovaps	xmm14, xmmword ptr [rsp + 0x140]
     6aa:      	vmovaps	xmm15, xmmword ptr [rsp + 0x150]
     6b3:      	add	rsp, 0x168
     6ba:      	pop	rbx
     6bb:      	pop	rbp
     6bc:      	pop	rdi
     6bd:      	pop	rsi
     6be:      	pop	r12
     6c0:      	pop	r13
     6c2:      	pop	r14
     6c4:      	pop	r15
     6c6:      	vzeroupper
     6c9:      	ret
     6ca:      	mov	qword ptr [rsp + 0xa8], r8
     6d2:      	and	r8, -0x8
     6d6:      	mov	qword ptr [rsp + 0x30], r8
     6db:      	xor	eax, eax
     6dd:      	nop	dword ptr [rax]
     6e0:      	mov	qword ptr [rsp + 0x78], rax
     6e5:      	mov	rbx, rax
     6e8:      	mov	rsi, rax
     6eb:      	or	rbx, 0x1
     6ef:      	or	rsi, 0x2
     6f3:      	mov	r9, rax
     6f6:      	mov	r15, rax
     6f9:      	or	r9, 0x3
     6fd:      	or	r15, 0x4
     701:      	mov	rdi, rax
     704:      	mov	r13, rax
     707:      	or	rdi, 0x5
     70b:      	mov	qword ptr [rsp], rdi
     70f:      	or	r13, 0x6
     713:      	mov	qword ptr [rsp + 0x8], r13
     718:      	mov	r12, rax
     71b:      	mov	r14, qword ptr [rsp + 0x78]
     720:      	or	r12, 0x7
     724:      	shl	r14, 0x8
     728:      	mov	rax, rbx
     72b:      	mov	r10, rsi
     72e:      	shl	rax, 0x8
     732:      	shl	r10, 0x8
     736:      	mov	r8, r9
     739:      	mov	rbp, r15
     73c:      	shl	r8, 0x8
     740:      	shl	rbp, 0x8
     744:      	shl	rdi, 0x8
     748:      	mov	r11, qword ptr [rsp + 0x78]
     74d:      	shl	r11, 0x7
     751:      	mov	qword ptr [rsp + 0x70], r11
     756:      	shl	rbx, 0x7
     75a:      	mov	qword ptr [rsp + 0x38], rbx
     75f:      	shl	r13, 0x8
     763:      	shl	rsi, 0x7
     767:      	mov	qword ptr [rsp + 0x20], rsi
     76c:      	shl	r9, 0x7
     770:      	mov	rbx, r9
     773:      	mov	r9, r12
     776:      	shl	r9, 0x8
     77a:      	vmovss	xmm1, dword ptr [rcx + rbp + 0x8c]
     783:      	vmovss	xmm2, dword ptr [rcx + r14 + 0x8c]
     78d:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rdi + 0x8c], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     798:      	mov	rsi, rax
     79b:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rax + 0x8c], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     7a6:      	vmovss	xmm3, dword ptr [rcx + rbp]
     7ab:      	vmovss	xmm5, dword ptr [rcx + rbp + 0x4]
     7b1:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x8]
     7b7:      	vmovss	xmm4, dword ptr [rcx + rbp + 0xc]
     7bd:      	vinsertps	xmm6, xmm3, dword ptr [rcx + rdi], 0x10 # xmm6 = xmm3[0],mem[0],xmm3[2,3]
     7c4:      	vmovss	xmm9, dword ptr [rcx + r14]
     7ca:      	vmovss	xmm10, dword ptr [rcx + r14 + 0x4]
     7d1:      	vinsertps	xmm3, xmm1, dword ptr [rcx + r13 + 0x8c], 0x20 # xmm3 = xmm1[0,1],mem[0],xmm1[3]
     7dc:      	vmovss	xmm11, dword ptr [rcx + r14 + 0x8]
     7e3:      	vmovss	xmm7, dword ptr [rcx + r14 + 0xc]
     7ea:      	vinsertps	xmm1, xmm2, dword ptr [rcx + r10 + 0x8c], 0x20 # xmm1 = xmm2[0,1],mem[0],xmm2[3]
     7f5:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rax], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
     7fc:      	vinsertps	xmm2, xmm6, dword ptr [rcx + r13], 0x20 # xmm2 = xmm6[0,1],mem[0],xmm6[3]
     803:      	vinsertps	xmm6, xmm5, dword ptr [rcx + rdi + 0x4], 0x10 # xmm6 = xmm5[0],mem[0],xmm5[2,3]
     80b:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r10], 0x20 # xmm5 = xmm9[0,1],mem[0],xmm9[3]
     812:      	vinsertps	xmm9, xmm10, dword ptr [rcx + rax + 0x4], 0x10 # xmm9 = xmm10[0],mem[0],xmm10[2,3]
     81a:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0x4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     822:      	vinsertps	xmm10, xmm8, dword ptr [rcx + rdi + 0x8], 0x10 # xmm10 = xmm8[0],mem[0],xmm8[2,3]
     82a:      	vinsertps	xmm8, xmm9, dword ptr [rcx + r10 + 0x4], 0x20 # xmm8 = xmm9[0,1],mem[0],xmm9[3]
     832:      	vinsertps	xmm9, xmm11, dword ptr [rcx + rax + 0x8], 0x10 # xmm9 = xmm11[0],mem[0],xmm11[2,3]
     83a:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r13 + 0x8], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
     842:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rdi + 0xc], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     84a:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r10 + 0x8], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
     852:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rax + 0xc], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     85a:      	vinsertps	xmm11, xmm4, dword ptr [rcx + r13 + 0xc], 0x20 # xmm11 = xmm4[0,1],mem[0],xmm4[3]
     862:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0xc], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     86a:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x8c], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     875:      	shl	r15, 0x7
     879:      	vmovss	xmm12, dword ptr [rcx + rbp + 0x80]
     882:      	vinsertps	xmm4, xmm1, dword ptr [rcx + r8 + 0x8c], 0x30 # xmm4 = xmm1[0,1,2],mem[0]
     88d:      	mov	rax, rdi
     890:      	vinsertps	xmm1, xmm12, dword ptr [rcx + rdi + 0x80], 0x10 # xmm1 = xmm12[0],mem[0],xmm12[2,3]
     89b:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r9], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     8a2:      	vinsertps	xmm12, xmm1, dword ptr [rcx + r13 + 0x80], 0x20 # xmm12 = xmm1[0,1],mem[0],xmm1[3]
     8ad:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     8b4:      	mov	r11, qword ptr [rsp]
     8b8:      	shl	r11, 0x7
     8bc:      	vmovss	xmm13, dword ptr [rcx + r14 + 0x80]
     8c6:      	vinsertps	xmm1, xmm6, dword ptr [rcx + r9 + 0x4], 0x30 # xmm1 = xmm6[0,1,2],mem[0]
     8ce:      	vinsertps	xmm6, xmm13, dword ptr [rcx + rsi + 0x80], 0x10 # xmm6 = xmm13[0],mem[0],xmm13[2,3]
     8d9:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r8 + 0x4], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     8e1:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x80], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     8ec:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r9 + 0x8], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     8f4:      	mov	rdi, qword ptr [rsp + 0x8]
     8f9:      	shl	rdi, 0x7
     8fd:      	vmovss	xmm13, dword ptr [rcx + rbp + 0x84]
     906:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r8 + 0x8], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     90e:      	vinsertps	xmm13, xmm13, dword ptr [rcx + rax + 0x84], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
     919:      	mov	qword ptr [rsp + 0xb0], rax
     921:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r9 + 0xc], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
     929:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r13 + 0x84], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
     934:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r8 + 0xc], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     93c:      	shl	r12, 0x7
     940:      	vmovss	xmm14, dword ptr [rcx + r14 + 0x84]
     94a:      	mov	qword ptr [rsp + 0x40], r14
     94f:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r9 + 0x80], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
     95a:      	mov	qword ptr [rsp + 0x80], rsi
     962:      	vinsertps	xmm14, xmm14, dword ptr [rcx + rsi + 0x84], 0x10 # xmm14 = xmm14[0],mem[0],xmm14[2,3]
     96d:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r8 + 0x80], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     978:      	mov	qword ptr [rsp + 0x50], r10
     97d:      	vinsertps	xmm14, xmm14, dword ptr [rcx + r10 + 0x84], 0x20 # xmm14 = xmm14[0,1],mem[0],xmm14[3]
     988:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r9 + 0x84], 0x30 # xmm13 = xmm13[0,1,2],mem[0]
     993:      	mov	qword ptr [rsp + 0x10], r9
     998:      	vinsertf128	ymm3, ymm4, xmm3, 0x1
     99e:      	vinsertps	xmm14, xmm14, dword ptr [rcx + r8 + 0x84], 0x30 # xmm14 = xmm14[0,1,2],mem[0]
     9a9:      	mov	qword ptr [rsp + 0x18], r8
     9ae:      	vinsertf128	ymm4, ymm5, xmm2, 0x1
     9b4:      	vmovss	xmm2, dword ptr [rcx + rbp + 0x88]
     9bd:      	vinsertps	xmm5, xmm2, dword ptr [rcx + rax + 0x88], 0x10 # xmm5 = xmm2[0],mem[0],xmm2[2,3]
     9c8:      	vinsertf128	ymm2, ymm8, xmm1, 0x1
     9ce:      	vinsertf128	ymm1, ymm9, xmm10, 0x1
     9d4:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x88], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     9df:      	vmulps	ymm9, ymm3, ymm4
     9e3:      	vinsertf128	ymm7, ymm7, xmm11, 0x1
     9e9:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r9 + 0x88], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     9f4:      	vmulps	ymm10, ymm3, ymm2
     9f8:      	vmovss	xmm8, dword ptr [rcx + r14 + 0x88]
     a02:      	vinsertps	xmm11, xmm8, dword ptr [rcx + rsi + 0x88], 0x10 # xmm11 = xmm8[0],mem[0],xmm8[2,3]
     a0d:      	vmulps	ymm15, ymm3, ymm1
     a11:      	vinsertf128	ymm8, ymm6, xmm12, 0x1
     a17:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r10 + 0x88], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
     a22:      	vmulps	ymm12, ymm8, ymm7
     a26:      	vinsertf128	ymm6, ymm14, xmm13, 0x1
     a2c:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r8 + 0x88], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
     a37:      	vaddps	ymm9, ymm9, ymm12
     a3c:      	vmulps	ymm12, ymm7, ymm6
     a40:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
     a46:      	vmulps	ymm11, ymm7, ymm5
     a4a:      	vaddps	ymm10, ymm10, ymm12
     a4f:      	vaddps	ymm11, ymm15, ymm11
     a54:      	vmulps	ymm12, ymm1, ymm6
     a58:      	vmulps	ymm13, ymm2, ymm5
     a5c:      	vsubps	ymm12, ymm12, ymm13
     a61:      	vmulps	ymm13, ymm4, ymm5
     a65:      	vmulps	ymm14, ymm8, ymm1
     a69:      	vsubps	ymm13, ymm13, ymm14
     a6e:      	vaddps	ymm12, ymm9, ymm12
     a73:      	vmulps	ymm9, ymm8, ymm2
     a77:      	vmulps	ymm14, ymm4, ymm6
     a7b:      	vsubps	ymm9, ymm9, ymm14
     a80:      	vaddps	ymm10, ymm10, ymm13
     a85:      	mov	r10, qword ptr [rsp + 0x70]
     a8a:      	vmovss	dword ptr [rdx + r10], xmm12
     a90:      	mov	rsi, qword ptr [rsp + 0x38]
     a95:      	vextractps	dword ptr [rdx + rsi], xmm12, 0x1
     a9c:      	vaddps	ymm9, ymm9, ymm11
     aa1:      	mov	r14, qword ptr [rsp + 0x20]
     aa6:      	vextractps	dword ptr [rdx + r14], xmm12, 0x2
     aad:      	vextractps	dword ptr [rdx + rbx], xmm12, 0x3
     ab4:      	vextractf128	xmm11, ymm12, 0x1
     aba:      	mov	r9, r15
     abd:      	vmovss	dword ptr [rdx + r15], xmm11
     ac3:      	vextractps	dword ptr [rdx + r11], xmm11, 0x1
     aca:      	vmulps	ymm3, ymm3, ymm7
     ace:      	vextractps	dword ptr [rdx + rdi], xmm11, 0x2
     ad5:      	vmulps	ymm4, ymm8, ymm4
     ad9:      	vextractps	dword ptr [rdx + r12], xmm11, 0x3
     ae0:      	vmovss	dword ptr [rdx + r10 + 0x4], xmm10
     ae7:      	vextractps	dword ptr [rdx + rsi + 0x4], xmm10, 0x1
     aef:      	vxorps	xmm0, xmm0, xmm0
     af3:      	vaddps	ymm4, ymm4, ymm0
     af7:      	vextractps	dword ptr [rdx + r14 + 0x4], xmm10, 0x2
     aff:      	vextractf128	xmm7, ymm10, 0x1
     b05:      	vextractps	dword ptr [rdx + rbx + 0x4], xmm10, 0x3
     b0d:      	vmovss	dword ptr [rdx + r9 + 0x4], xmm7
     b14:      	vextractps	dword ptr [rdx + r11 + 0x4], xmm7, 0x1
     b1c:      	vmulps	ymm2, ymm2, ymm6
     b20:      	vextractps	dword ptr [rdx + rdi + 0x4], xmm7, 0x2
     b28:      	vaddps	ymm2, ymm4, ymm2
     b2c:      	vextractps	dword ptr [rdx + r12 + 0x4], xmm7, 0x3
     b34:      	vmovss	dword ptr [rdx + r10 + 0x8], xmm9
     b3b:      	vextractps	dword ptr [rdx + rsi + 0x8], xmm9, 0x1
     b43:      	vmulps	ymm1, ymm1, ymm5
     b47:      	vextractps	dword ptr [rdx + r14 + 0x8], xmm9, 0x2
     b4f:      	vextractf128	xmm4, ymm9, 0x1
     b55:      	vextractps	dword ptr [rdx + rbx + 0x8], xmm9, 0x3
     b5d:      	mov	qword ptr [rsp + 0x60], rbx
     b62:      	vmovss	dword ptr [rdx + r9 + 0x8], xmm4
     b69:      	vextractps	dword ptr [rdx + r11 + 0x8], xmm4, 0x1
     b71:      	vaddps	ymm1, ymm2, ymm1
     b75:      	mov	qword ptr [rsp + 0x8], rdi
     b7a:      	vextractps	dword ptr [rdx + rdi + 0x8], xmm4, 0x2
     b82:      	mov	qword ptr [rsp + 0x68], r12
     b87:      	vextractps	dword ptr [rdx + r12 + 0x8], xmm4, 0x3
     b8f:      	vsubps	ymm1, ymm3, ymm1
     b93:      	vmovss	dword ptr [rdx + r10 + 0xc], xmm1
     b9a:      	mov	rax, r10
     b9d:      	vextractps	dword ptr [rdx + rsi + 0xc], xmm1, 0x1
     ba5:      	vextractps	dword ptr [rdx + r14 + 0xc], xmm1, 0x2
     bad:      	vextractps	dword ptr [rdx + rbx + 0xc], xmm1, 0x3
     bb5:      	vextractf128	xmm1, ymm1, 0x1
     bbb:      	vmovss	dword ptr [rdx + r9 + 0xc], xmm1
     bc2:      	vextractps	dword ptr [rdx + r11 + 0xc], xmm1, 0x1
     bca:      	vextractps	dword ptr [rdx + rdi + 0xc], xmm1, 0x2
     bd2:      	vextractps	dword ptr [rdx + r12 + 0xc], xmm1, 0x3
     bda:      	vmovss	xmm1, dword ptr [rcx + rbp + 0x9c]
     be3:      	mov	r15, qword ptr [rsp + 0xb0]
     beb:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r15 + 0x9c], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     bf6:      	mov	r14, qword ptr [rsp + 0x40]
     bfb:      	vmovss	xmm2, dword ptr [rcx + r14 + 0x9c]
     c05:      	mov	rsi, qword ptr [rsp + 0x80]
     c0d:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x9c], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     c18:      	vmovss	xmm3, dword ptr [rcx + rbp + 0x10]
     c1e:      	vmovss	xmm5, dword ptr [rcx + rbp + 0x14]
     c24:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x18]
     c2a:      	vmovss	xmm4, dword ptr [rcx + rbp + 0x1c]
     c30:      	mov	r8, rbp
     c33:      	vinsertps	xmm6, xmm3, dword ptr [rcx + r15 + 0x10], 0x10 # xmm6 = xmm3[0],mem[0],xmm3[2,3]
     c3b:      	mov	rbp, r15
     c3e:      	vmovss	xmm9, dword ptr [rcx + r14 + 0x10]
     c45:      	vmovss	xmm10, dword ptr [rcx + r14 + 0x14]
     c4c:      	vinsertps	xmm3, xmm1, dword ptr [rcx + r13 + 0x9c], 0x20 # xmm3 = xmm1[0,1],mem[0],xmm1[3]
     c57:      	vmovss	xmm11, dword ptr [rcx + r14 + 0x18]
     c5e:      	vmovss	xmm7, dword ptr [rcx + r14 + 0x1c]
     c65:      	mov	r10, qword ptr [rsp + 0x50]
     c6a:      	vinsertps	xmm1, xmm2, dword ptr [rcx + r10 + 0x9c], 0x20 # xmm1 = xmm2[0,1],mem[0],xmm2[3]
     c75:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0x10], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
     c7d:      	vinsertps	xmm2, xmm6, dword ptr [rcx + r13 + 0x10], 0x20 # xmm2 = xmm6[0,1],mem[0],xmm6[3]
     c85:      	vinsertps	xmm6, xmm5, dword ptr [rcx + r15 + 0x14], 0x10 # xmm6 = xmm5[0],mem[0],xmm5[2,3]
     c8d:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r10 + 0x10], 0x20 # xmm5 = xmm9[0,1],mem[0],xmm9[3]
     c95:      	vinsertps	xmm9, xmm10, dword ptr [rcx + rsi + 0x14], 0x10 # xmm9 = xmm10[0],mem[0],xmm10[2,3]
     c9d:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0x14], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     ca5:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x18], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     cad:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r10 + 0x14], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
     cb5:      	vinsertps	xmm10, xmm11, dword ptr [rcx + rsi + 0x18], 0x10 # xmm10 = xmm11[0],mem[0],xmm11[2,3]
     cbd:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0x18], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     cc5:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x1c], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     ccd:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r10 + 0x18], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
     cd5:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rsi + 0x1c], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     cdd:      	mov	rbx, r13
     ce0:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x1c], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     ce8:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x1c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     cf0:      	mov	r15, qword ptr [rsp + 0x10]
     cf5:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x9c], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     d00:      	mov	r13, r8
     d03:      	vmovss	xmm11, dword ptr [rcx + r8 + 0x90]
     d0d:      	mov	r8, qword ptr [rsp + 0x18]
     d12:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r8 + 0x9c], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     d1d:      	vinsertps	xmm11, xmm11, dword ptr [rcx + rbp + 0x90], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
     d28:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0x10], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     d30:      	vinsertps	xmm11, xmm11, dword ptr [rcx + rbx + 0x90], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
     d3b:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r8 + 0x10], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     d43:      	vmovss	xmm12, dword ptr [rcx + r14 + 0x90]
     d4d:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r15 + 0x14], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     d55:      	vinsertps	xmm12, xmm12, dword ptr [rcx + rsi + 0x90], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
     d60:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r8 + 0x14], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     d68:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r10 + 0x90], 0x20 # xmm12 = xmm12[0,1],mem[0],xmm12[3]
     d73:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x18], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     d7b:      	vmovss	xmm13, dword ptr [rcx + r13 + 0x94]
     d85:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r8 + 0x18], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     d8d:      	vinsertps	xmm13, xmm13, dword ptr [rcx + rbp + 0x94], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
     d98:      	vinsertps	xmm14, xmm4, dword ptr [rcx + r15 + 0x1c], 0x30 # xmm14 = xmm4[0,1,2],mem[0]
     da0:      	vinsertps	xmm4, xmm13, dword ptr [rcx + rbx + 0x94], 0x20 # xmm4 = xmm13[0,1],mem[0],xmm13[3]
     dab:      	mov	qword ptr [rsp + 0x90], rbx
     db3:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r8 + 0x1c], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     dbb:      	vmovss	xmm13, dword ptr [rcx + r14 + 0x94]
     dc5:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r15 + 0x90], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
     dd0:      	vinsertps	xmm13, xmm13, dword ptr [rcx + rsi + 0x94], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
     ddb:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r8 + 0x90], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
     de6:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r10 + 0x94], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
     df1:      	vinsertps	xmm15, xmm4, dword ptr [rcx + r15 + 0x94], 0x30 # xmm15 = xmm4[0,1,2],mem[0]
     dfc:      	vinsertf128	ymm3, ymm1, xmm3, 0x1
     e02:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r8 + 0x94], 0x30 # xmm13 = xmm13[0,1,2],mem[0]
     e0d:      	vinsertf128	ymm4, ymm5, xmm2, 0x1
     e13:      	vmovss	xmm1, dword ptr [rcx + r13 + 0x98]
     e1d:      	vinsertps	xmm5, xmm1, dword ptr [rcx + rbp + 0x98], 0x10 # xmm5 = xmm1[0],mem[0],xmm1[2,3]
     e28:      	vinsertf128	ymm2, ymm9, xmm6, 0x1
     e2e:      	vinsertf128	ymm1, ymm10, xmm8, 0x1
     e34:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbx + 0x98], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     e3f:      	vmulps	ymm9, ymm3, ymm4
     e43:      	vinsertf128	ymm7, ymm7, xmm14, 0x1
     e49:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x98], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     e54:      	vmulps	ymm10, ymm3, ymm2
     e58:      	vmovss	xmm6, dword ptr [rcx + r14 + 0x98]
     e62:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rsi + 0x98], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
     e6d:      	vmulps	ymm14, ymm3, ymm1
     e71:      	vinsertf128	ymm8, ymm12, xmm11, 0x1
     e77:      	vinsertps	xmm11, xmm6, dword ptr [rcx + r10 + 0x98], 0x20 # xmm11 = xmm6[0,1],mem[0],xmm6[3]
     e82:      	vmulps	ymm12, ymm8, ymm7
     e86:      	vinsertf128	ymm6, ymm13, xmm15, 0x1
     e8c:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r8 + 0x98], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
     e97:      	vaddps	ymm9, ymm9, ymm12
     e9c:      	vmulps	ymm12, ymm7, ymm6
     ea0:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
     ea6:      	vmulps	ymm11, ymm7, ymm5
     eaa:      	vaddps	ymm10, ymm10, ymm12
     eaf:      	vaddps	ymm11, ymm14, ymm11
     eb4:      	vmulps	ymm12, ymm1, ymm6
     eb8:      	vmulps	ymm13, ymm2, ymm5
     ebc:      	vsubps	ymm12, ymm12, ymm13
     ec1:      	vmulps	ymm13, ymm4, ymm5
     ec5:      	vmulps	ymm14, ymm8, ymm1
     ec9:      	vsubps	ymm13, ymm13, ymm14
     ece:      	vaddps	ymm12, ymm9, ymm12
     ed3:      	vmulps	ymm9, ymm8, ymm2
     ed7:      	vmulps	ymm14, ymm4, ymm6
     edb:      	vsubps	ymm9, ymm9, ymm14
     ee0:      	vaddps	ymm10, ymm10, ymm13
     ee5:      	mov	r15, rax
     ee8:      	vmovss	dword ptr [rdx + rax + 0x10], xmm12
     eee:      	mov	r14, qword ptr [rsp + 0x38]
     ef3:      	vextractps	dword ptr [rdx + r14 + 0x10], xmm12, 0x1
     efb:      	vaddps	ymm9, ymm9, ymm11
     f00:      	mov	rax, qword ptr [rsp + 0x20]
     f05:      	vextractps	dword ptr [rdx + rax + 0x10], xmm12, 0x2
     f0d:      	mov	rsi, qword ptr [rsp + 0x60]
     f12:      	vextractps	dword ptr [rdx + rsi + 0x10], xmm12, 0x3
     f1a:      	vextractf128	xmm11, ymm12, 0x1
     f20:      	mov	rbx, r9
     f23:      	vmovss	dword ptr [rdx + r9 + 0x10], xmm11
     f2a:      	vextractps	dword ptr [rdx + r11 + 0x10], xmm11, 0x1
     f32:      	vmulps	ymm3, ymm3, ymm7
     f36:      	mov	r8, qword ptr [rsp + 0x8]
     f3b:      	vextractps	dword ptr [rdx + r8 + 0x10], xmm11, 0x2
     f43:      	vmulps	ymm4, ymm8, ymm4
     f47:      	mov	r12, qword ptr [rsp + 0x68]
     f4c:      	vextractps	dword ptr [rdx + r12 + 0x10], xmm11, 0x3
     f54:      	vmovss	dword ptr [rdx + r15 + 0x14], xmm10
     f5b:      	vextractps	dword ptr [rdx + r14 + 0x14], xmm10, 0x1
     f63:      	vaddps	ymm4, ymm4, ymm0
     f67:      	vextractps	dword ptr [rdx + rax + 0x14], xmm10, 0x2
     f6f:      	vextractf128	xmm7, ymm10, 0x1
     f75:      	mov	r9, rsi
     f78:      	vextractps	dword ptr [rdx + rsi + 0x14], xmm10, 0x3
     f80:      	vmovss	dword ptr [rdx + rbx + 0x14], xmm7
     f86:      	vextractps	dword ptr [rdx + r11 + 0x14], xmm7, 0x1
     f8e:      	vmulps	ymm2, ymm2, ymm6
     f92:      	vextractps	dword ptr [rdx + r8 + 0x14], xmm7, 0x2
     f9a:      	vaddps	ymm2, ymm4, ymm2
     f9e:      	vextractps	dword ptr [rdx + r12 + 0x14], xmm7, 0x3
     fa6:      	vmovss	dword ptr [rdx + r15 + 0x18], xmm9
     fad:      	vextractps	dword ptr [rdx + r14 + 0x18], xmm9, 0x1
     fb5:      	vmulps	ymm1, ymm1, ymm5
     fb9:      	vextractps	dword ptr [rdx + rax + 0x18], xmm9, 0x2
     fc1:      	vextractf128	xmm4, ymm9, 0x1
     fc7:      	vextractps	dword ptr [rdx + r9 + 0x18], xmm9, 0x3
     fcf:      	mov	rdi, r9
     fd2:      	mov	qword ptr [rsp + 0x28], rbx
     fd7:      	vmovss	dword ptr [rdx + rbx + 0x18], xmm4
     fdd:      	mov	qword ptr [rsp], r11
     fe1:      	vextractps	dword ptr [rdx + r11 + 0x18], xmm4, 0x1
     fe9:      	vaddps	ymm1, ymm2, ymm1
     fed:      	mov	r9, r8
     ff0:      	vextractps	dword ptr [rdx + r8 + 0x18], xmm4, 0x2
     ff8:      	vextractps	dword ptr [rdx + r12 + 0x18], xmm4, 0x3
    1000:      	vsubps	ymm1, ymm3, ymm1
    1004:      	vmovss	dword ptr [rdx + r15 + 0x1c], xmm1
    100b:      	vextractps	dword ptr [rdx + r14 + 0x1c], xmm1, 0x1
    1013:      	vextractps	dword ptr [rdx + rax + 0x1c], xmm1, 0x2
    101b:      	vextractps	dword ptr [rdx + rdi + 0x1c], xmm1, 0x3
    1023:      	vextractf128	xmm1, ymm1, 0x1
    1029:      	vmovss	dword ptr [rdx + rbx + 0x1c], xmm1
    102f:      	vextractps	dword ptr [rdx + r11 + 0x1c], xmm1, 0x1
    1037:      	vextractps	dword ptr [rdx + r8 + 0x1c], xmm1, 0x2
    103f:      	vextractps	dword ptr [rdx + r12 + 0x1c], xmm1, 0x3
    1047:      	mov	rax, r13
    104a:      	vmovss	xmm1, dword ptr [rcx + r13 + 0xac]
    1054:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0xac], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    105f:      	mov	rbx, qword ptr [rsp + 0x40]
    1064:      	vmovss	xmm2, dword ptr [rcx + rbx + 0xac]
    106d:      	mov	rsi, qword ptr [rsp + 0x80]
    1075:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0xac], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    1080:      	vmovss	xmm3, dword ptr [rcx + r13 + 0x20]
    1087:      	vmovss	xmm5, dword ptr [rcx + r13 + 0x24]
    108e:      	vmovss	xmm8, dword ptr [rcx + r13 + 0x28]
    1095:      	vmovss	xmm4, dword ptr [rcx + r13 + 0x2c]
    109c:      	vinsertps	xmm6, xmm3, dword ptr [rcx + rbp + 0x20], 0x10 # xmm6 = xmm3[0],mem[0],xmm3[2,3]
    10a4:      	vmovss	xmm9, dword ptr [rcx + rbx + 0x20]
    10aa:      	vmovss	xmm10, dword ptr [rcx + rbx + 0x24]
    10b0:      	mov	r14, qword ptr [rsp + 0x90]
    10b8:      	vinsertps	xmm3, xmm1, dword ptr [rcx + r14 + 0xac], 0x20 # xmm3 = xmm1[0,1],mem[0],xmm1[3]
    10c3:      	vmovss	xmm11, dword ptr [rcx + rbx + 0x28]
    10c9:      	vmovss	xmm7, dword ptr [rcx + rbx + 0x2c]
    10cf:      	mov	r10, qword ptr [rsp + 0x50]
    10d4:      	vinsertps	xmm1, xmm2, dword ptr [rcx + r10 + 0xac], 0x20 # xmm1 = xmm2[0,1],mem[0],xmm2[3]
    10df:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0x20], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    10e7:      	vinsertps	xmm2, xmm6, dword ptr [rcx + r14 + 0x20], 0x20 # xmm2 = xmm6[0,1],mem[0],xmm6[3]
    10ef:      	mov	r13, rbp
    10f2:      	vinsertps	xmm6, xmm5, dword ptr [rcx + rbp + 0x24], 0x10 # xmm6 = xmm5[0],mem[0],xmm5[2,3]
    10fa:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r10 + 0x20], 0x20 # xmm5 = xmm9[0,1],mem[0],xmm9[3]
    1102:      	vinsertps	xmm9, xmm10, dword ptr [rcx + rsi + 0x24], 0x10 # xmm9 = xmm10[0],mem[0],xmm10[2,3]
    110a:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r14 + 0x24], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1112:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0x28], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    111a:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r10 + 0x24], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    1122:      	vinsertps	xmm10, xmm11, dword ptr [rcx + rsi + 0x28], 0x10 # xmm10 = xmm11[0],mem[0],xmm11[2,3]
    112a:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r14 + 0x28], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1132:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rbp + 0x2c], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    113a:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r10 + 0x28], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
    1142:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rsi + 0x2c], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    114a:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r14 + 0x2c], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1152:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x2c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    115a:      	mov	r15, qword ptr [rsp + 0x10]
    115f:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0xac], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    116a:      	vmovss	xmm11, dword ptr [rcx + rax + 0xa0]
    1173:      	mov	r11, qword ptr [rsp + 0x18]
    1178:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0xac], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1183:      	vinsertps	xmm11, xmm11, dword ptr [rcx + rbp + 0xa0], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
    118e:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0x20], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1196:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r14 + 0xa0], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
    11a1:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x20], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    11a9:      	vmovss	xmm12, dword ptr [rcx + rbx + 0xa0]
    11b2:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r15 + 0x24], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    11ba:      	vinsertps	xmm12, xmm12, dword ptr [rcx + rsi + 0xa0], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
    11c5:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0x24], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    11cd:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r10 + 0xa0], 0x20 # xmm12 = xmm12[0,1],mem[0],xmm12[3]
    11d8:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x28], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    11e0:      	vmovss	xmm13, dword ptr [rcx + rax + 0xa4]
    11e9:      	mov	rbp, rax
    11ec:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r11 + 0x28], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
    11f4:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r13 + 0xa4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    11ff:      	vinsertps	xmm14, xmm4, dword ptr [rcx + r15 + 0x2c], 0x30 # xmm14 = xmm4[0,1,2],mem[0]
    1207:      	vinsertps	xmm4, xmm13, dword ptr [rcx + r14 + 0xa4], 0x20 # xmm4 = xmm13[0,1],mem[0],xmm13[3]
    1212:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0x2c], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    121a:      	vmovss	xmm13, dword ptr [rcx + rbx + 0xa4]
    1223:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r15 + 0xa0], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    122e:      	vinsertps	xmm13, xmm13, dword ptr [rcx + rsi + 0xa4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    1239:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r11 + 0xa0], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
    1244:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r10 + 0xa4], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
    124f:      	vinsertps	xmm15, xmm4, dword ptr [rcx + r15 + 0xa4], 0x30 # xmm15 = xmm4[0,1,2],mem[0]
    125a:      	vinsertf128	ymm3, ymm1, xmm3, 0x1
    1260:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r11 + 0xa4], 0x30 # xmm13 = xmm13[0,1,2],mem[0]
    126b:      	vinsertf128	ymm4, ymm5, xmm2, 0x1
    1271:      	vmovss	xmm1, dword ptr [rcx + rax + 0xa8]
    127a:      	vinsertps	xmm5, xmm1, dword ptr [rcx + r13 + 0xa8], 0x10 # xmm5 = xmm1[0],mem[0],xmm1[2,3]
    1285:      	vinsertf128	ymm2, ymm9, xmm6, 0x1
    128b:      	vinsertf128	ymm1, ymm10, xmm8, 0x1
    1291:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r14 + 0xa8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    129c:      	vmulps	ymm9, ymm3, ymm4
    12a0:      	vinsertf128	ymm7, ymm7, xmm14, 0x1
    12a6:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0xa8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    12b1:      	vmulps	ymm10, ymm3, ymm2
    12b5:      	vmovss	xmm6, dword ptr [rcx + rbx + 0xa8]
    12be:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rsi + 0xa8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    12c9:      	mov	r15, rsi
    12cc:      	vmulps	ymm14, ymm3, ymm1
    12d0:      	vinsertf128	ymm8, ymm12, xmm11, 0x1
    12d6:      	vinsertps	xmm11, xmm6, dword ptr [rcx + r10 + 0xa8], 0x20 # xmm11 = xmm6[0,1],mem[0],xmm6[3]
    12e1:      	vmulps	ymm12, ymm8, ymm7
    12e5:      	vinsertf128	ymm6, ymm13, xmm15, 0x1
    12eb:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r11 + 0xa8], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    12f6:      	vaddps	ymm9, ymm9, ymm12
    12fb:      	vmulps	ymm12, ymm7, ymm6
    12ff:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
    1305:      	vmulps	ymm11, ymm7, ymm5
    1309:      	vaddps	ymm10, ymm10, ymm12
    130e:      	vaddps	ymm11, ymm14, ymm11
    1313:      	vmulps	ymm12, ymm1, ymm6
    1317:      	vmulps	ymm13, ymm2, ymm5
    131b:      	vsubps	ymm12, ymm12, ymm13
    1320:      	vmulps	ymm13, ymm4, ymm5
    1324:      	vmulps	ymm14, ymm8, ymm1
    1328:      	vsubps	ymm13, ymm13, ymm14
    132d:      	vaddps	ymm12, ymm9, ymm12
    1332:      	vmulps	ymm9, ymm8, ymm2
    1336:      	vmulps	ymm14, ymm4, ymm6
    133a:      	vsubps	ymm9, ymm9, ymm14
    133f:      	vaddps	ymm10, ymm10, ymm13
    1344:      	mov	rsi, qword ptr [rsp + 0x70]
    1349:      	vmovss	dword ptr [rdx + rsi + 0x20], xmm12
    134f:      	mov	r14, qword ptr [rsp + 0x38]
    1354:      	vextractps	dword ptr [rdx + r14 + 0x20], xmm12, 0x1
    135c:      	vaddps	ymm9, ymm9, ymm11
    1361:      	mov	rax, qword ptr [rsp + 0x20]
    1366:      	vextractps	dword ptr [rdx + rax + 0x20], xmm12, 0x2
    136e:      	vextractps	dword ptr [rdx + rdi + 0x20], xmm12, 0x3
    1376:      	vextractf128	xmm11, ymm12, 0x1
    137c:      	mov	r10, qword ptr [rsp + 0x28]
    1381:      	vmovss	dword ptr [rdx + r10 + 0x20], xmm11
    1388:      	mov	r8, qword ptr [rsp]
    138c:      	vextractps	dword ptr [rdx + r8 + 0x20], xmm11, 0x1
    1394:      	vmulps	ymm3, ymm3, ymm7
    1398:      	vextractps	dword ptr [rdx + r9 + 0x20], xmm11, 0x2
    13a0:      	vmulps	ymm4, ymm8, ymm4
    13a4:      	vextractps	dword ptr [rdx + r12 + 0x20], xmm11, 0x3
    13ac:      	vmovss	dword ptr [rdx + rsi + 0x24], xmm10
    13b2:      	vextractps	dword ptr [rdx + r14 + 0x24], xmm10, 0x1
    13ba:      	vaddps	ymm4, ymm4, ymm0
    13be:      	vextractps	dword ptr [rdx + rax + 0x24], xmm10, 0x2
    13c6:      	vextractf128	xmm7, ymm10, 0x1
    13cc:      	vextractps	dword ptr [rdx + rdi + 0x24], xmm10, 0x3
    13d4:      	mov	rbx, rdi
    13d7:      	vmovss	dword ptr [rdx + r10 + 0x24], xmm7
    13de:      	vextractps	dword ptr [rdx + r8 + 0x24], xmm7, 0x1
    13e6:      	vmulps	ymm2, ymm2, ymm6
    13ea:      	vextractps	dword ptr [rdx + r9 + 0x24], xmm7, 0x2
    13f2:      	vaddps	ymm2, ymm4, ymm2
    13f6:      	vextractps	dword ptr [rdx + r12 + 0x24], xmm7, 0x3
    13fe:      	vmovss	dword ptr [rdx + rsi + 0x28], xmm9
    1404:      	mov	r11, r14
    1407:      	vextractps	dword ptr [rdx + r14 + 0x28], xmm9, 0x1
    140f:      	vmulps	ymm1, ymm1, ymm5
    1413:      	vextractps	dword ptr [rdx + rax + 0x28], xmm9, 0x2
    141b:      	mov	r14, rax
    141e:      	vextractf128	xmm4, ymm9, 0x1
    1424:      	vextractps	dword ptr [rdx + rdi + 0x28], xmm9, 0x3
    142c:      	mov	rax, r10
    142f:      	vmovss	dword ptr [rdx + r10 + 0x28], xmm4
    1436:      	vextractps	dword ptr [rdx + r8 + 0x28], xmm4, 0x1
    143e:      	mov	r10, r8
    1441:      	vaddps	ymm1, ymm2, ymm1
    1445:      	mov	r8, r9
    1448:      	vextractps	dword ptr [rdx + r9 + 0x28], xmm4, 0x2
    1450:      	vextractps	dword ptr [rdx + r12 + 0x28], xmm4, 0x3
    1458:      	vsubps	ymm1, ymm3, ymm1
    145c:      	vmovss	dword ptr [rdx + rsi + 0x2c], xmm1
    1462:      	mov	rdi, rsi
    1465:      	vextractps	dword ptr [rdx + r11 + 0x2c], xmm1, 0x1
    146d:      	mov	r9, r11
    1470:      	vextractps	dword ptr [rdx + r14 + 0x2c], xmm1, 0x2
    1478:      	vextractps	dword ptr [rdx + rbx + 0x2c], xmm1, 0x3
    1480:      	vextractf128	xmm1, ymm1, 0x1
    1486:      	vmovss	dword ptr [rdx + rax + 0x2c], xmm1
    148c:      	vextractps	dword ptr [rdx + r10 + 0x2c], xmm1, 0x1
    1494:      	vextractps	dword ptr [rdx + r8 + 0x2c], xmm1, 0x2
    149c:      	vextractps	dword ptr [rdx + r12 + 0x2c], xmm1, 0x3
    14a4:      	vmovss	xmm1, dword ptr [rcx + rbp + 0xbc]
    14ad:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0xbc], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    14b8:      	mov	rbx, qword ptr [rsp + 0x40]
    14bd:      	vmovss	xmm2, dword ptr [rcx + rbx + 0xbc]
    14c6:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0xbc], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    14d1:      	vmovss	xmm3, dword ptr [rcx + rbp + 0x30]
    14d7:      	vmovss	xmm5, dword ptr [rcx + rbp + 0x34]
    14dd:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x38]
    14e3:      	vmovss	xmm4, dword ptr [rcx + rbp + 0x3c]
    14e9:      	vinsertps	xmm6, xmm3, dword ptr [rcx + r13 + 0x30], 0x10 # xmm6 = xmm3[0],mem[0],xmm3[2,3]
    14f1:      	vmovss	xmm9, dword ptr [rcx + rbx + 0x30]
    14f7:      	vmovss	xmm10, dword ptr [rcx + rbx + 0x34]
    14fd:      	mov	r14, qword ptr [rsp + 0x90]
    1505:      	vinsertps	xmm3, xmm1, dword ptr [rcx + r14 + 0xbc], 0x20 # xmm3 = xmm1[0,1],mem[0],xmm1[3]
    1510:      	vmovss	xmm11, dword ptr [rcx + rbx + 0x38]
    1516:      	vmovss	xmm7, dword ptr [rcx + rbx + 0x3c]
    151c:      	mov	r10, qword ptr [rsp + 0x50]
    1521:      	vinsertps	xmm1, xmm2, dword ptr [rcx + r10 + 0xbc], 0x20 # xmm1 = xmm2[0,1],mem[0],xmm2[3]
    152c:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r15 + 0x30], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1534:      	vinsertps	xmm2, xmm6, dword ptr [rcx + r14 + 0x30], 0x20 # xmm2 = xmm6[0,1],mem[0],xmm6[3]
    153c:      	vinsertps	xmm6, xmm5, dword ptr [rcx + r13 + 0x34], 0x10 # xmm6 = xmm5[0],mem[0],xmm5[2,3]
    1544:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r10 + 0x30], 0x20 # xmm5 = xmm9[0,1],mem[0],xmm9[3]
    154c:      	vinsertps	xmm9, xmm10, dword ptr [rcx + r15 + 0x34], 0x10 # xmm9 = xmm10[0],mem[0],xmm10[2,3]
    1554:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r14 + 0x34], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    155c:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0x38], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1564:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r10 + 0x34], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    156c:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r15 + 0x38], 0x10 # xmm10 = xmm11[0],mem[0],xmm11[2,3]
    1574:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r14 + 0x38], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    157c:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x3c], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    1584:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r10 + 0x38], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
    158c:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0x3c], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1594:      	mov	rsi, r15
    1597:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r14 + 0x3c], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    159f:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x3c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    15a7:      	mov	r15, qword ptr [rsp + 0x10]
    15ac:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0xbc], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    15b7:      	vmovss	xmm11, dword ptr [rcx + rbp + 0xb0]
    15c0:      	mov	r11, qword ptr [rsp + 0x18]
    15c5:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0xbc], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    15d0:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r13 + 0xb0], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
    15db:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0x30], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    15e3:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r14 + 0xb0], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
    15ee:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x30], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    15f6:      	vmovss	xmm12, dword ptr [rcx + rbx + 0xb0]
    15ff:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r15 + 0x34], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    1607:      	vinsertps	xmm12, xmm12, dword ptr [rcx + rsi + 0xb0], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
    1612:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0x34], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    161a:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r10 + 0xb0], 0x20 # xmm12 = xmm12[0,1],mem[0],xmm12[3]
    1625:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x38], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    162d:      	vmovss	xmm13, dword ptr [rcx + rbp + 0xb4]
    1636:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r11 + 0x38], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
    163e:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r13 + 0xb4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    1649:      	vinsertps	xmm14, xmm4, dword ptr [rcx + r15 + 0x3c], 0x30 # xmm14 = xmm4[0,1,2],mem[0]
    1651:      	vinsertps	xmm4, xmm13, dword ptr [rcx + r14 + 0xb4], 0x20 # xmm4 = xmm13[0,1],mem[0],xmm13[3]
    165c:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0x3c], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1664:      	vmovss	xmm13, dword ptr [rcx + rbx + 0xb4]
    166d:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r15 + 0xb0], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    1678:      	vinsertps	xmm13, xmm13, dword ptr [rcx + rsi + 0xb4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    1683:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r11 + 0xb0], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
    168e:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r10 + 0xb4], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
    1699:      	vinsertps	xmm15, xmm4, dword ptr [rcx + r15 + 0xb4], 0x30 # xmm15 = xmm4[0,1,2],mem[0]
    16a4:      	vinsertf128	ymm3, ymm1, xmm3, 0x1
    16aa:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r11 + 0xb4], 0x30 # xmm13 = xmm13[0,1,2],mem[0]
    16b5:      	vinsertf128	ymm4, ymm5, xmm2, 0x1
    16bb:      	vmovss	xmm1, dword ptr [rcx + rbp + 0xb8]
    16c4:      	vinsertps	xmm5, xmm1, dword ptr [rcx + r13 + 0xb8], 0x10 # xmm5 = xmm1[0],mem[0],xmm1[2,3]
    16cf:      	vinsertf128	ymm2, ymm9, xmm6, 0x1
    16d5:      	vinsertf128	ymm1, ymm10, xmm8, 0x1
    16db:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r14 + 0xb8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    16e6:      	vmulps	ymm9, ymm3, ymm4
    16ea:      	vinsertf128	ymm7, ymm7, xmm14, 0x1
    16f0:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0xb8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    16fb:      	vmulps	ymm10, ymm3, ymm2
    16ff:      	vmovss	xmm6, dword ptr [rcx + rbx + 0xb8]
    1708:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rsi + 0xb8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    1713:      	mov	r15, rsi
    1716:      	vmulps	ymm14, ymm3, ymm1
    171a:      	vinsertf128	ymm8, ymm12, xmm11, 0x1
    1720:      	vinsertps	xmm11, xmm6, dword ptr [rcx + r10 + 0xb8], 0x20 # xmm11 = xmm6[0,1],mem[0],xmm6[3]
    172b:      	vmulps	ymm12, ymm8, ymm7
    172f:      	vinsertf128	ymm6, ymm13, xmm15, 0x1
    1735:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r11 + 0xb8], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    1740:      	vaddps	ymm9, ymm9, ymm12
    1745:      	vmulps	ymm12, ymm7, ymm6
    1749:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
    174f:      	vmulps	ymm11, ymm7, ymm5
    1753:      	vaddps	ymm10, ymm10, ymm12
    1758:      	vaddps	ymm11, ymm14, ymm11
    175d:      	vmulps	ymm12, ymm1, ymm6
    1761:      	vmulps	ymm13, ymm2, ymm5
    1765:      	vsubps	ymm12, ymm12, ymm13
    176a:      	vmulps	ymm13, ymm4, ymm5
    176e:      	vmulps	ymm14, ymm8, ymm1
    1772:      	vsubps	ymm13, ymm13, ymm14
    1777:      	vaddps	ymm12, ymm9, ymm12
    177c:      	vmulps	ymm9, ymm8, ymm2
    1780:      	vmulps	ymm14, ymm4, ymm6
    1784:      	vsubps	ymm9, ymm9, ymm14
    1789:      	vaddps	ymm10, ymm10, ymm13
    178e:      	mov	rbx, rdi
    1791:      	vmovss	dword ptr [rdx + rdi + 0x30], xmm12
    1797:      	vextractps	dword ptr [rdx + r9 + 0x30], xmm12, 0x1
    179f:      	vaddps	ymm9, ymm9, ymm11
    17a4:      	mov	r14, qword ptr [rsp + 0x20]
    17a9:      	vextractps	dword ptr [rdx + r14 + 0x30], xmm12, 0x2
    17b1:      	mov	rsi, qword ptr [rsp + 0x60]
    17b6:      	vextractps	dword ptr [rdx + rsi + 0x30], xmm12, 0x3
    17be:      	vextractf128	xmm11, ymm12, 0x1
    17c4:      	mov	r10, qword ptr [rsp + 0x28]
    17c9:      	vmovss	dword ptr [rdx + r10 + 0x30], xmm11
    17d0:      	mov	rax, qword ptr [rsp]
    17d4:      	vextractps	dword ptr [rdx + rax + 0x30], xmm11, 0x1
    17dc:      	vmulps	ymm3, ymm3, ymm7
    17e0:      	mov	r11, qword ptr [rsp + 0x8]
    17e5:      	vextractps	dword ptr [rdx + r11 + 0x30], xmm11, 0x2
    17ed:      	vmulps	ymm4, ymm8, ymm4
    17f1:      	vextractps	dword ptr [rdx + r12 + 0x30], xmm11, 0x3
    17f9:      	vmovss	dword ptr [rdx + rdi + 0x34], xmm10
    17ff:      	vextractps	dword ptr [rdx + r9 + 0x34], xmm10, 0x1
    1807:      	vaddps	ymm4, ymm4, ymm0
    180b:      	vextractps	dword ptr [rdx + r14 + 0x34], xmm10, 0x2
    1813:      	vextractf128	xmm7, ymm10, 0x1
    1819:      	vextractps	dword ptr [rdx + rsi + 0x34], xmm10, 0x3
    1821:      	vmovss	dword ptr [rdx + r10 + 0x34], xmm7
    1828:      	vextractps	dword ptr [rdx + rax + 0x34], xmm7, 0x1
    1830:      	vmulps	ymm2, ymm2, ymm6
    1834:      	vextractps	dword ptr [rdx + r11 + 0x34], xmm7, 0x2
    183c:      	vaddps	ymm2, ymm4, ymm2
    1840:      	vextractps	dword ptr [rdx + r12 + 0x34], xmm7, 0x3
    1848:      	vmovss	dword ptr [rdx + rdi + 0x38], xmm9
    184e:      	vextractps	dword ptr [rdx + r9 + 0x38], xmm9, 0x1
    1856:      	vmulps	ymm1, ymm1, ymm5
    185a:      	vextractps	dword ptr [rdx + r14 + 0x38], xmm9, 0x2
    1862:      	vextractf128	xmm4, ymm9, 0x1
    1868:      	vextractps	dword ptr [rdx + rsi + 0x38], xmm9, 0x3
    1870:      	vmovss	dword ptr [rdx + r10 + 0x38], xmm4
    1877:      	vextractps	dword ptr [rdx + rax + 0x38], xmm4, 0x1
    187f:      	vaddps	ymm1, ymm2, ymm1
    1883:      	vextractps	dword ptr [rdx + r11 + 0x38], xmm4, 0x2
    188b:      	vextractps	dword ptr [rdx + r12 + 0x38], xmm4, 0x3
    1893:      	vsubps	ymm1, ymm3, ymm1
    1897:      	vmovss	dword ptr [rdx + rbx + 0x3c], xmm1
    189d:      	vextractps	dword ptr [rdx + r9 + 0x3c], xmm1, 0x1
    18a5:      	vextractps	dword ptr [rdx + r14 + 0x3c], xmm1, 0x2
    18ad:      	vextractps	dword ptr [rdx + rsi + 0x3c], xmm1, 0x3
    18b5:      	mov	rdi, rsi
    18b8:      	vextractf128	xmm1, ymm1, 0x1
    18be:      	vmovss	dword ptr [rdx + r10 + 0x3c], xmm1
    18c5:      	vextractps	dword ptr [rdx + rax + 0x3c], xmm1, 0x1
    18cd:      	vextractps	dword ptr [rdx + r11 + 0x3c], xmm1, 0x2
    18d5:      	vextractps	dword ptr [rdx + r12 + 0x3c], xmm1, 0x3
    18dd:      	vmovss	xmm1, dword ptr [rcx + rbp + 0xcc]
    18e6:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0xcc], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    18f1:      	mov	rax, qword ptr [rsp + 0x40]
    18f6:      	vmovss	xmm2, dword ptr [rcx + rax + 0xcc]
    18ff:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0xcc], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    190a:      	vmovss	xmm3, dword ptr [rcx + rbp + 0x40]
    1910:      	vmovss	xmm5, dword ptr [rcx + rbp + 0x44]
    1916:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x48]
    191c:      	vmovss	xmm4, dword ptr [rcx + rbp + 0x4c]
    1922:      	mov	r8, rbp
    1925:      	vinsertps	xmm6, xmm3, dword ptr [rcx + r13 + 0x40], 0x10 # xmm6 = xmm3[0],mem[0],xmm3[2,3]
    192d:      	vmovss	xmm9, dword ptr [rcx + rax + 0x40]
    1933:      	vmovss	xmm10, dword ptr [rcx + rax + 0x44]
    1939:      	mov	rbp, qword ptr [rsp + 0x90]
    1941:      	vinsertps	xmm3, xmm1, dword ptr [rcx + rbp + 0xcc], 0x20 # xmm3 = xmm1[0,1],mem[0],xmm1[3]
    194c:      	vmovss	xmm11, dword ptr [rcx + rax + 0x48]
    1952:      	vmovss	xmm7, dword ptr [rcx + rax + 0x4c]
    1958:      	mov	r10, qword ptr [rsp + 0x50]
    195d:      	vinsertps	xmm1, xmm2, dword ptr [rcx + r10 + 0xcc], 0x20 # xmm1 = xmm2[0,1],mem[0],xmm2[3]
    1968:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r15 + 0x40], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1970:      	vinsertps	xmm2, xmm6, dword ptr [rcx + rbp + 0x40], 0x20 # xmm2 = xmm6[0,1],mem[0],xmm6[3]
    1978:      	vinsertps	xmm6, xmm5, dword ptr [rcx + r13 + 0x44], 0x10 # xmm6 = xmm5[0],mem[0],xmm5[2,3]
    1980:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r10 + 0x40], 0x20 # xmm5 = xmm9[0,1],mem[0],xmm9[3]
    1988:      	vinsertps	xmm9, xmm10, dword ptr [rcx + r15 + 0x44], 0x10 # xmm9 = xmm10[0],mem[0],xmm10[2,3]
    1990:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0x44], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1998:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0x48], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    19a0:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r10 + 0x44], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    19a8:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r15 + 0x48], 0x10 # xmm10 = xmm11[0],mem[0],xmm11[2,3]
    19b0:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0x48], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    19b8:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x4c], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    19c0:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r10 + 0x48], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
    19c8:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0x4c], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    19d0:      	mov	rsi, r15
    19d3:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rbp + 0x4c], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    19db:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x4c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    19e3:      	mov	r15, qword ptr [rsp + 0x10]
    19e8:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0xcc], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    19f3:      	vmovss	xmm11, dword ptr [rcx + r8 + 0xc0]
    19fd:      	mov	r11, qword ptr [rsp + 0x18]
    1a02:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0xcc], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1a0d:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r13 + 0xc0], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
    1a18:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0x40], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1a20:      	vinsertps	xmm11, xmm11, dword ptr [rcx + rbp + 0xc0], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
    1a2b:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x40], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    1a33:      	vmovss	xmm12, dword ptr [rcx + rax + 0xc0]
    1a3c:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r15 + 0x44], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    1a44:      	vinsertps	xmm12, xmm12, dword ptr [rcx + rsi + 0xc0], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
    1a4f:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0x44], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    1a57:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r10 + 0xc0], 0x20 # xmm12 = xmm12[0,1],mem[0],xmm12[3]
    1a62:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x48], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    1a6a:      	vmovss	xmm13, dword ptr [rcx + r8 + 0xc4]
    1a74:      	mov	qword ptr [rsp + 0xb8], r8
    1a7c:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r11 + 0x48], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
    1a84:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r13 + 0xc4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    1a8f:      	vinsertps	xmm14, xmm4, dword ptr [rcx + r15 + 0x4c], 0x30 # xmm14 = xmm4[0,1,2],mem[0]
    1a97:      	vinsertps	xmm4, xmm13, dword ptr [rcx + rbp + 0xc4], 0x20 # xmm4 = xmm13[0,1],mem[0],xmm13[3]
    1aa2:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0x4c], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1aaa:      	vmovss	xmm13, dword ptr [rcx + rax + 0xc4]
    1ab3:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r15 + 0xc0], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    1abe:      	vinsertps	xmm13, xmm13, dword ptr [rcx + rsi + 0xc4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    1ac9:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r11 + 0xc0], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
    1ad4:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r10 + 0xc4], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
    1adf:      	vinsertps	xmm15, xmm4, dword ptr [rcx + r15 + 0xc4], 0x30 # xmm15 = xmm4[0,1,2],mem[0]
    1aea:      	vinsertf128	ymm3, ymm1, xmm3, 0x1
    1af0:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r11 + 0xc4], 0x30 # xmm13 = xmm13[0,1,2],mem[0]
    1afb:      	vinsertf128	ymm4, ymm5, xmm2, 0x1
    1b01:      	vmovss	xmm1, dword ptr [rcx + r8 + 0xc8]
    1b0b:      	vinsertps	xmm5, xmm1, dword ptr [rcx + r13 + 0xc8], 0x10 # xmm5 = xmm1[0],mem[0],xmm1[2,3]
    1b16:      	vinsertf128	ymm2, ymm9, xmm6, 0x1
    1b1c:      	vinsertf128	ymm1, ymm10, xmm8, 0x1
    1b22:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xc8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1b2d:      	vmulps	ymm9, ymm3, ymm4
    1b31:      	vinsertf128	ymm7, ymm7, xmm14, 0x1
    1b37:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0xc8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    1b42:      	vmulps	ymm10, ymm3, ymm2
    1b46:      	vmovss	xmm6, dword ptr [rcx + rax + 0xc8]
    1b4f:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rsi + 0xc8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    1b5a:      	mov	r15, rsi
    1b5d:      	vmulps	ymm14, ymm3, ymm1
    1b61:      	vinsertf128	ymm8, ymm12, xmm11, 0x1
    1b67:      	vinsertps	xmm11, xmm6, dword ptr [rcx + r10 + 0xc8], 0x20 # xmm11 = xmm6[0,1],mem[0],xmm6[3]
    1b72:      	vmulps	ymm12, ymm8, ymm7
    1b76:      	vinsertf128	ymm6, ymm13, xmm15, 0x1
    1b7c:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r11 + 0xc8], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    1b87:      	vaddps	ymm9, ymm9, ymm12
    1b8c:      	vmulps	ymm12, ymm7, ymm6
    1b90:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
    1b96:      	vmulps	ymm11, ymm7, ymm5
    1b9a:      	vaddps	ymm10, ymm10, ymm12
    1b9f:      	vaddps	ymm11, ymm14, ymm11
    1ba4:      	vmulps	ymm12, ymm1, ymm6
    1ba8:      	vmulps	ymm13, ymm2, ymm5
    1bac:      	vsubps	ymm12, ymm12, ymm13
    1bb1:      	vmulps	ymm13, ymm4, ymm5
    1bb5:      	vmulps	ymm14, ymm8, ymm1
    1bb9:      	vsubps	ymm13, ymm13, ymm14
    1bbe:      	vaddps	ymm12, ymm9, ymm12
    1bc3:      	vmulps	ymm9, ymm8, ymm2
    1bc7:      	vmulps	ymm14, ymm4, ymm6
    1bcb:      	vsubps	ymm9, ymm9, ymm14
    1bd0:      	vaddps	ymm10, ymm10, ymm13
    1bd5:      	mov	r12, rbx
    1bd8:      	vmovss	dword ptr [rdx + rbx + 0x40], xmm12
    1bde:      	mov	rax, qword ptr [rsp + 0x38]
    1be3:      	vextractps	dword ptr [rdx + rax + 0x40], xmm12, 0x1
    1beb:      	vaddps	ymm9, ymm9, ymm11
    1bf0:      	mov	r8, r14
    1bf3:      	vextractps	dword ptr [rdx + r14 + 0x40], xmm12, 0x2
    1bfb:      	vextractps	dword ptr [rdx + rdi + 0x40], xmm12, 0x3
    1c03:      	vextractf128	xmm11, ymm12, 0x1
    1c09:      	mov	rbx, qword ptr [rsp + 0x28]
    1c0e:      	vmovss	dword ptr [rdx + rbx + 0x40], xmm11
    1c14:      	mov	r14, qword ptr [rsp]
    1c18:      	vextractps	dword ptr [rdx + r14 + 0x40], xmm11, 0x1
    1c20:      	vmulps	ymm3, ymm3, ymm7
    1c24:      	mov	rsi, qword ptr [rsp + 0x8]
    1c29:      	vextractps	dword ptr [rdx + rsi + 0x40], xmm11, 0x2
    1c31:      	vmulps	ymm4, ymm8, ymm4
    1c35:      	mov	r10, qword ptr [rsp + 0x68]
    1c3a:      	vextractps	dword ptr [rdx + r10 + 0x40], xmm11, 0x3
    1c42:      	vmovss	dword ptr [rdx + r12 + 0x44], xmm10
    1c49:      	vextractps	dword ptr [rdx + rax + 0x44], xmm10, 0x1
    1c51:      	vaddps	ymm4, ymm4, ymm0
    1c55:      	vextractps	dword ptr [rdx + r8 + 0x44], xmm10, 0x2
    1c5d:      	vextractf128	xmm7, ymm10, 0x1
    1c63:      	vextractps	dword ptr [rdx + rdi + 0x44], xmm10, 0x3
    1c6b:      	vmovss	dword ptr [rdx + rbx + 0x44], xmm7
    1c71:      	vextractps	dword ptr [rdx + r14 + 0x44], xmm7, 0x1
    1c79:      	vmulps	ymm2, ymm2, ymm6
    1c7d:      	vextractps	dword ptr [rdx + rsi + 0x44], xmm7, 0x2
    1c85:      	vaddps	ymm2, ymm4, ymm2
    1c89:      	vextractps	dword ptr [rdx + r10 + 0x44], xmm7, 0x3
    1c91:      	vmovss	dword ptr [rdx + r12 + 0x48], xmm9
    1c98:      	vextractps	dword ptr [rdx + rax + 0x48], xmm9, 0x1
    1ca0:      	vmulps	ymm1, ymm1, ymm5
    1ca4:      	vextractps	dword ptr [rdx + r8 + 0x48], xmm9, 0x2
    1cac:      	vextractf128	xmm4, ymm9, 0x1
    1cb2:      	mov	r9, rdi
    1cb5:      	vextractps	dword ptr [rdx + rdi + 0x48], xmm9, 0x3
    1cbd:      	vmovss	dword ptr [rdx + rbx + 0x48], xmm4
    1cc3:      	vextractps	dword ptr [rdx + r14 + 0x48], xmm4, 0x1
    1ccb:      	vaddps	ymm1, ymm2, ymm1
    1ccf:      	vextractps	dword ptr [rdx + rsi + 0x48], xmm4, 0x2
    1cd7:      	vextractps	dword ptr [rdx + r10 + 0x48], xmm4, 0x3
    1cdf:      	vsubps	ymm1, ymm3, ymm1
    1ce3:      	vmovss	dword ptr [rdx + r12 + 0x4c], xmm1
    1cea:      	vextractps	dword ptr [rdx + rax + 0x4c], xmm1, 0x1
    1cf2:      	vextractps	dword ptr [rdx + r8 + 0x4c], xmm1, 0x2
    1cfa:      	vextractps	dword ptr [rdx + rdi + 0x4c], xmm1, 0x3
    1d02:      	vextractf128	xmm1, ymm1, 0x1
    1d08:      	vmovss	dword ptr [rdx + rbx + 0x4c], xmm1
    1d0e:      	vextractps	dword ptr [rdx + r14 + 0x4c], xmm1, 0x1
    1d16:      	vextractps	dword ptr [rdx + rsi + 0x4c], xmm1, 0x2
    1d1e:      	vextractps	dword ptr [rdx + r10 + 0x4c], xmm1, 0x3
    1d26:      	mov	r14, r10
    1d29:      	mov	r11, qword ptr [rsp + 0xb8]
    1d31:      	vmovss	xmm1, dword ptr [rcx + r11 + 0xdc]
    1d3b:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0xdc], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1d46:      	mov	r8, qword ptr [rsp + 0x40]
    1d4b:      	vmovss	xmm2, dword ptr [rcx + r8 + 0xdc]
    1d55:      	mov	rsi, r15
    1d58:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0xdc], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    1d63:      	vmovss	xmm3, dword ptr [rcx + r11 + 0x50]
    1d6a:      	vmovss	xmm5, dword ptr [rcx + r11 + 0x54]
    1d71:      	vmovss	xmm8, dword ptr [rcx + r11 + 0x58]
    1d78:      	vmovss	xmm4, dword ptr [rcx + r11 + 0x5c]
    1d7f:      	vinsertps	xmm6, xmm3, dword ptr [rcx + r13 + 0x50], 0x10 # xmm6 = xmm3[0],mem[0],xmm3[2,3]
    1d87:      	vmovss	xmm9, dword ptr [rcx + r8 + 0x50]
    1d8e:      	vmovss	xmm10, dword ptr [rcx + r8 + 0x54]
    1d95:      	mov	r15, rbp
    1d98:      	vinsertps	xmm3, xmm1, dword ptr [rcx + rbp + 0xdc], 0x20 # xmm3 = xmm1[0,1],mem[0],xmm1[3]
    1da3:      	vmovss	xmm11, dword ptr [rcx + r8 + 0x58]
    1daa:      	vmovss	xmm7, dword ptr [rcx + r8 + 0x5c]
    1db1:      	mov	r10, qword ptr [rsp + 0x50]
    1db6:      	vinsertps	xmm1, xmm2, dword ptr [rcx + r10 + 0xdc], 0x20 # xmm1 = xmm2[0,1],mem[0],xmm2[3]
    1dc1:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0x50], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1dc9:      	vinsertps	xmm2, xmm6, dword ptr [rcx + rbp + 0x50], 0x20 # xmm2 = xmm6[0,1],mem[0],xmm6[3]
    1dd1:      	vinsertps	xmm6, xmm5, dword ptr [rcx + r13 + 0x54], 0x10 # xmm6 = xmm5[0],mem[0],xmm5[2,3]
    1dd9:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r10 + 0x50], 0x20 # xmm5 = xmm9[0,1],mem[0],xmm9[3]
    1de1:      	vinsertps	xmm9, xmm10, dword ptr [rcx + rsi + 0x54], 0x10 # xmm9 = xmm10[0],mem[0],xmm10[2,3]
    1de9:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0x54], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1df1:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0x58], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1df9:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r10 + 0x54], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    1e01:      	vinsertps	xmm10, xmm11, dword ptr [rcx + rsi + 0x58], 0x10 # xmm10 = xmm11[0],mem[0],xmm11[2,3]
    1e09:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0x58], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1e11:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x5c], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    1e19:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r10 + 0x58], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
    1e21:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rsi + 0x5c], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1e29:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rbp + 0x5c], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1e31:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x5c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1e39:      	mov	rax, qword ptr [rsp + 0x10]
    1e3e:      	vinsertps	xmm3, xmm3, dword ptr [rcx + rax + 0xdc], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1e49:      	mov	rbp, r11
    1e4c:      	vmovss	xmm11, dword ptr [rcx + r11 + 0xd0]
    1e56:      	mov	r11, qword ptr [rsp + 0x18]
    1e5b:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0xdc], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1e66:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r13 + 0xd0], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
    1e71:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rax + 0x50], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1e79:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r15 + 0xd0], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
    1e84:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x50], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    1e8c:      	vmovss	xmm12, dword ptr [rcx + r8 + 0xd0]
    1e96:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rax + 0x54], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    1e9e:      	vinsertps	xmm12, xmm12, dword ptr [rcx + rsi + 0xd0], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
    1ea9:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0x54], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    1eb1:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r10 + 0xd0], 0x20 # xmm12 = xmm12[0,1],mem[0],xmm12[3]
    1ebc:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rax + 0x58], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    1ec4:      	vmovss	xmm13, dword ptr [rcx + rbp + 0xd4]
    1ecd:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r11 + 0x58], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
    1ed5:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r13 + 0xd4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    1ee0:      	vinsertps	xmm14, xmm4, dword ptr [rcx + rax + 0x5c], 0x30 # xmm14 = xmm4[0,1,2],mem[0]
    1ee8:      	vinsertps	xmm4, xmm13, dword ptr [rcx + r15 + 0xd4], 0x20 # xmm4 = xmm13[0,1],mem[0],xmm13[3]
    1ef3:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0x5c], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1efb:      	vmovss	xmm13, dword ptr [rcx + r8 + 0xd4]
    1f05:      	vinsertps	xmm11, xmm11, dword ptr [rcx + rax + 0xd0], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    1f10:      	vinsertps	xmm13, xmm13, dword ptr [rcx + rsi + 0xd4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    1f1b:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r11 + 0xd0], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
    1f26:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r10 + 0xd4], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
    1f31:      	vinsertps	xmm15, xmm4, dword ptr [rcx + rax + 0xd4], 0x30 # xmm15 = xmm4[0,1,2],mem[0]
    1f3c:      	vinsertf128	ymm3, ymm1, xmm3, 0x1
    1f42:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r11 + 0xd4], 0x30 # xmm13 = xmm13[0,1,2],mem[0]
    1f4d:      	vinsertf128	ymm4, ymm5, xmm2, 0x1
    1f53:      	vmovss	xmm1, dword ptr [rcx + rbp + 0xd8]
    1f5c:      	vinsertps	xmm5, xmm1, dword ptr [rcx + r13 + 0xd8], 0x10 # xmm5 = xmm1[0],mem[0],xmm1[2,3]
    1f67:      	vinsertf128	ymm2, ymm9, xmm6, 0x1
    1f6d:      	vinsertf128	ymm1, ymm10, xmm8, 0x1
    1f73:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0xd8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1f7e:      	vmulps	ymm9, ymm3, ymm4
    1f82:      	vinsertf128	ymm7, ymm7, xmm14, 0x1
    1f88:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rax + 0xd8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    1f93:      	vmulps	ymm10, ymm3, ymm2
    1f97:      	vmovss	xmm6, dword ptr [rcx + r8 + 0xd8]
    1fa1:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rsi + 0xd8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    1fac:      	vmulps	ymm14, ymm3, ymm1
    1fb0:      	vinsertf128	ymm8, ymm12, xmm11, 0x1
    1fb6:      	vinsertps	xmm11, xmm6, dword ptr [rcx + r10 + 0xd8], 0x20 # xmm11 = xmm6[0,1],mem[0],xmm6[3]
    1fc1:      	vmulps	ymm12, ymm8, ymm7
    1fc5:      	vinsertf128	ymm6, ymm13, xmm15, 0x1
    1fcb:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r11 + 0xd8], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    1fd6:      	vaddps	ymm9, ymm9, ymm12
    1fdb:      	vmulps	ymm12, ymm7, ymm6
    1fdf:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
    1fe5:      	vmulps	ymm11, ymm7, ymm5
    1fe9:      	vaddps	ymm10, ymm10, ymm12
    1fee:      	vaddps	ymm11, ymm14, ymm11
    1ff3:      	vmulps	ymm12, ymm1, ymm6
    1ff7:      	vmulps	ymm13, ymm2, ymm5
    1ffb:      	vsubps	ymm12, ymm12, ymm13
    2000:      	vmulps	ymm13, ymm4, ymm5
    2004:      	vmulps	ymm14, ymm8, ymm1
    2008:      	vsubps	ymm13, ymm13, ymm14
    200d:      	vaddps	ymm12, ymm9, ymm12
    2012:      	vmulps	ymm9, ymm8, ymm2
    2016:      	vmulps	ymm14, ymm4, ymm6
    201a:      	vsubps	ymm9, ymm9, ymm14
    201f:      	vaddps	ymm10, ymm10, ymm13
    2024:      	mov	rdi, r12
    2027:      	vmovss	dword ptr [rdx + r12 + 0x50], xmm12
    202e:      	mov	rax, qword ptr [rsp + 0x38]
    2033:      	vextractps	dword ptr [rdx + rax + 0x50], xmm12, 0x1
    203b:      	vaddps	ymm9, ymm9, ymm11
    2040:      	mov	rbx, qword ptr [rsp + 0x20]
    2045:      	vextractps	dword ptr [rdx + rbx + 0x50], xmm12, 0x2
    204d:      	mov	r10, r9
    2050:      	vextractps	dword ptr [rdx + r9 + 0x50], xmm12, 0x3
    2058:      	vextractf128	xmm11, ymm12, 0x1
    205e:      	mov	r9, qword ptr [rsp + 0x28]
    2063:      	vmovss	dword ptr [rdx + r9 + 0x50], xmm11
    206a:      	mov	r8, qword ptr [rsp]
    206e:      	vextractps	dword ptr [rdx + r8 + 0x50], xmm11, 0x1
    2076:      	vmulps	ymm3, ymm3, ymm7
    207a:      	mov	r11, qword ptr [rsp + 0x8]
    207f:      	vextractps	dword ptr [rdx + r11 + 0x50], xmm11, 0x2
    2087:      	vmulps	ymm4, ymm8, ymm4
    208b:      	vextractps	dword ptr [rdx + r14 + 0x50], xmm11, 0x3
    2093:      	vmovss	dword ptr [rdx + rdi + 0x54], xmm10
    2099:      	vextractps	dword ptr [rdx + rax + 0x54], xmm10, 0x1
    20a1:      	vaddps	ymm4, ymm4, ymm0
    20a5:      	vextractps	dword ptr [rdx + rbx + 0x54], xmm10, 0x2
    20ad:      	vextractf128	xmm7, ymm10, 0x1
    20b3:      	vextractps	dword ptr [rdx + r10 + 0x54], xmm10, 0x3
    20bb:      	vmovss	dword ptr [rdx + r9 + 0x54], xmm7
    20c2:      	vextractps	dword ptr [rdx + r8 + 0x54], xmm7, 0x1
    20ca:      	vmulps	ymm2, ymm2, ymm6
    20ce:      	vextractps	dword ptr [rdx + r11 + 0x54], xmm7, 0x2
    20d6:      	vaddps	ymm2, ymm4, ymm2
    20da:      	vextractps	dword ptr [rdx + r14 + 0x54], xmm7, 0x3
    20e2:      	vmovss	dword ptr [rdx + rdi + 0x58], xmm9
    20e8:      	vextractps	dword ptr [rdx + rax + 0x58], xmm9, 0x1
    20f0:      	vmulps	ymm1, ymm1, ymm5
    20f4:      	mov	rsi, rbx
    20f7:      	vextractps	dword ptr [rdx + rbx + 0x58], xmm9, 0x2
    20ff:      	vextractf128	xmm4, ymm9, 0x1
    2105:      	vextractps	dword ptr [rdx + r10 + 0x58], xmm9, 0x3
    210d:      	mov	rbx, r10
    2110:      	vmovss	dword ptr [rdx + r9 + 0x58], xmm4
    2117:      	vextractps	dword ptr [rdx + r8 + 0x58], xmm4, 0x1
    211f:      	vaddps	ymm1, ymm2, ymm1
    2123:      	vextractps	dword ptr [rdx + r11 + 0x58], xmm4, 0x2
    212b:      	vextractps	dword ptr [rdx + r14 + 0x58], xmm4, 0x3
    2133:      	vsubps	ymm1, ymm3, ymm1
    2137:      	vmovss	dword ptr [rdx + rdi + 0x5c], xmm1
    213d:      	mov	r10, rdi
    2140:      	vextractps	dword ptr [rdx + rax + 0x5c], xmm1, 0x1
    2148:      	mov	rdi, rax
    214b:      	vextractps	dword ptr [rdx + rsi + 0x5c], xmm1, 0x2
    2153:      	vextractps	dword ptr [rdx + rbx + 0x5c], xmm1, 0x3
    215b:      	vextractf128	xmm1, ymm1, 0x1
    2161:      	vmovss	dword ptr [rdx + r9 + 0x5c], xmm1
    2168:      	vextractps	dword ptr [rdx + r8 + 0x5c], xmm1, 0x1
    2170:      	vextractps	dword ptr [rdx + r11 + 0x5c], xmm1, 0x2
    2178:      	mov	rax, r11
    217b:      	vextractps	dword ptr [rdx + r14 + 0x5c], xmm1, 0x3
    2183:      	vmovss	xmm1, dword ptr [rcx + rbp + 0xec]
    218c:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0xec], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    2197:      	mov	r14, qword ptr [rsp + 0x40]
    219c:      	vmovss	xmm2, dword ptr [rcx + r14 + 0xec]
    21a6:      	mov	rsi, qword ptr [rsp + 0x80]
    21ae:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0xec], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    21b9:      	vmovss	xmm3, dword ptr [rcx + rbp + 0x60]
    21bf:      	vmovss	xmm5, dword ptr [rcx + rbp + 0x64]
    21c5:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x68]
    21cb:      	vmovss	xmm4, dword ptr [rcx + rbp + 0x6c]
    21d1:      	vinsertps	xmm6, xmm3, dword ptr [rcx + r13 + 0x60], 0x10 # xmm6 = xmm3[0],mem[0],xmm3[2,3]
    21d9:      	vmovss	xmm9, dword ptr [rcx + r14 + 0x60]
    21e0:      	vmovss	xmm10, dword ptr [rcx + r14 + 0x64]
    21e7:      	vinsertps	xmm3, xmm1, dword ptr [rcx + r15 + 0xec], 0x20 # xmm3 = xmm1[0,1],mem[0],xmm1[3]
    21f2:      	vmovss	xmm11, dword ptr [rcx + r14 + 0x68]
    21f9:      	vmovss	xmm7, dword ptr [rcx + r14 + 0x6c]
    2200:      	mov	r8, qword ptr [rsp + 0x50]
    2205:      	vinsertps	xmm1, xmm2, dword ptr [rcx + r8 + 0xec], 0x20 # xmm1 = xmm2[0,1],mem[0],xmm2[3]
    2210:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0x60], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    2218:      	vinsertps	xmm2, xmm6, dword ptr [rcx + r15 + 0x60], 0x20 # xmm2 = xmm6[0,1],mem[0],xmm6[3]
    2220:      	mov	r12, r15
    2223:      	vinsertps	xmm6, xmm5, dword ptr [rcx + r13 + 0x64], 0x10 # xmm6 = xmm5[0],mem[0],xmm5[2,3]
    222b:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r8 + 0x60], 0x20 # xmm5 = xmm9[0,1],mem[0],xmm9[3]
    2233:      	vinsertps	xmm9, xmm10, dword ptr [rcx + rsi + 0x64], 0x10 # xmm9 = xmm10[0],mem[0],xmm10[2,3]
    223b:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r15 + 0x64], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    2243:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0x68], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    224b:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r8 + 0x64], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    2253:      	vinsertps	xmm10, xmm11, dword ptr [rcx + rsi + 0x68], 0x10 # xmm10 = xmm11[0],mem[0],xmm11[2,3]
    225b:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x68], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    2263:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x6c], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    226b:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r8 + 0x68], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
    2273:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rsi + 0x6c], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    227b:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x6c], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    2283:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r8 + 0x6c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    228b:      	mov	r15, qword ptr [rsp + 0x10]
    2290:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0xec], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    229b:      	vmovss	xmm11, dword ptr [rcx + rbp + 0xe0]
    22a4:      	mov	r11, qword ptr [rsp + 0x18]
    22a9:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0xec], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    22b4:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r13 + 0xe0], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
    22bf:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0x60], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    22c7:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r12 + 0xe0], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
    22d2:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x60], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    22da:      	vmovss	xmm12, dword ptr [rcx + r14 + 0xe0]
    22e4:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r15 + 0x64], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    22ec:      	vinsertps	xmm12, xmm12, dword ptr [rcx + rsi + 0xe0], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
    22f7:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0x64], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    22ff:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r8 + 0xe0], 0x20 # xmm12 = xmm12[0,1],mem[0],xmm12[3]
    230a:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x68], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    2312:      	vmovss	xmm13, dword ptr [rcx + rbp + 0xe4]
    231b:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r11 + 0x68], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
    2323:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r13 + 0xe4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    232e:      	vinsertps	xmm14, xmm4, dword ptr [rcx + r15 + 0x6c], 0x30 # xmm14 = xmm4[0,1,2],mem[0]
    2336:      	vinsertps	xmm4, xmm13, dword ptr [rcx + r12 + 0xe4], 0x20 # xmm4 = xmm13[0,1],mem[0],xmm13[3]
    2341:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0x6c], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    2349:      	vmovss	xmm13, dword ptr [rcx + r14 + 0xe4]
    2353:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r15 + 0xe0], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    235e:      	vinsertps	xmm13, xmm13, dword ptr [rcx + rsi + 0xe4], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    2369:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r11 + 0xe0], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
    2374:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r8 + 0xe4], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
    237f:      	vinsertps	xmm15, xmm4, dword ptr [rcx + r15 + 0xe4], 0x30 # xmm15 = xmm4[0,1,2],mem[0]
    238a:      	vinsertf128	ymm3, ymm1, xmm3, 0x1
    2390:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r11 + 0xe4], 0x30 # xmm13 = xmm13[0,1,2],mem[0]
    239b:      	vinsertf128	ymm4, ymm5, xmm2, 0x1
    23a1:      	vmovss	xmm1, dword ptr [rcx + rbp + 0xe8]
    23aa:      	vinsertps	xmm5, xmm1, dword ptr [rcx + r13 + 0xe8], 0x10 # xmm5 = xmm1[0],mem[0],xmm1[2,3]
    23b5:      	vinsertf128	ymm2, ymm9, xmm6, 0x1
    23bb:      	vinsertf128	ymm1, ymm10, xmm8, 0x1
    23c1:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r12 + 0xe8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    23cc:      	vmulps	ymm9, ymm3, ymm4
    23d0:      	vinsertf128	ymm7, ymm7, xmm14, 0x1
    23d6:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0xe8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    23e1:      	vmulps	ymm10, ymm3, ymm2
    23e5:      	vmovss	xmm6, dword ptr [rcx + r14 + 0xe8]
    23ef:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rsi + 0xe8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    23fa:      	vmulps	ymm14, ymm3, ymm1
    23fe:      	vinsertf128	ymm8, ymm12, xmm11, 0x1
    2404:      	vinsertps	xmm11, xmm6, dword ptr [rcx + r8 + 0xe8], 0x20 # xmm11 = xmm6[0,1],mem[0],xmm6[3]
    240f:      	vmulps	ymm12, ymm8, ymm7
    2413:      	vinsertf128	ymm6, ymm13, xmm15, 0x1
    2419:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r11 + 0xe8], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    2424:      	vaddps	ymm9, ymm9, ymm12
    2429:      	vmulps	ymm12, ymm7, ymm6
    242d:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
    2433:      	vmulps	ymm11, ymm7, ymm5
    2437:      	vaddps	ymm10, ymm10, ymm12
    243c:      	vaddps	ymm11, ymm14, ymm11
    2441:      	vmulps	ymm12, ymm1, ymm6
    2445:      	vmulps	ymm13, ymm2, ymm5
    2449:      	vsubps	ymm12, ymm12, ymm13
    244e:      	vmulps	ymm13, ymm4, ymm5
    2452:      	vmulps	ymm14, ymm8, ymm1
    2456:      	vsubps	ymm13, ymm13, ymm14
    245b:      	vaddps	ymm12, ymm9, ymm12
    2460:      	vmulps	ymm9, ymm8, ymm2
    2464:      	vmulps	ymm14, ymm4, ymm6
    2468:      	vsubps	ymm9, ymm9, ymm14
    246d:      	vaddps	ymm10, ymm10, ymm13
    2472:      	mov	r9, r10
    2475:      	vmovss	dword ptr [rdx + r10 + 0x60], xmm12
    247c:      	vextractps	dword ptr [rdx + rdi + 0x60], xmm12, 0x1
    2484:      	vaddps	ymm9, ymm9, ymm11
    2489:      	mov	r11, qword ptr [rsp + 0x20]
    248e:      	vextractps	dword ptr [rdx + r11 + 0x60], xmm12, 0x2
    2496:      	mov	r8, qword ptr [rsp + 0x60]
    249b:      	vextractps	dword ptr [rdx + r8 + 0x60], xmm12, 0x3
    24a3:      	vextractf128	xmm11, ymm12, 0x1
    24a9:      	mov	r10, qword ptr [rsp + 0x28]
    24ae:      	vmovss	dword ptr [rdx + r10 + 0x60], xmm11
    24b5:      	mov	r15, qword ptr [rsp]
    24b9:      	vextractps	dword ptr [rdx + r15 + 0x60], xmm11, 0x1
    24c1:      	vmulps	ymm3, ymm3, ymm7
    24c5:      	mov	r14, rax
    24c8:      	vextractps	dword ptr [rdx + rax + 0x60], xmm11, 0x2
    24d0:      	vmulps	ymm4, ymm8, ymm4
    24d4:      	mov	rbx, qword ptr [rsp + 0x68]
    24d9:      	vextractps	dword ptr [rdx + rbx + 0x60], xmm11, 0x3
    24e1:      	vmovss	dword ptr [rdx + r9 + 0x64], xmm10
    24e8:      	vextractps	dword ptr [rdx + rdi + 0x64], xmm10, 0x1
    24f0:      	mov	rax, rdi
    24f3:      	vaddps	ymm4, ymm4, ymm0
    24f7:      	mov	rdi, r11
    24fa:      	vextractps	dword ptr [rdx + r11 + 0x64], xmm10, 0x2
    2502:      	vextractf128	xmm7, ymm10, 0x1
    2508:      	vextractps	dword ptr [rdx + r8 + 0x64], xmm10, 0x3
    2510:      	vmovss	dword ptr [rdx + r10 + 0x64], xmm7
    2517:      	vextractps	dword ptr [rdx + r15 + 0x64], xmm7, 0x1
    251f:      	vmulps	ymm2, ymm2, ymm6
    2523:      	vextractps	dword ptr [rdx + r14 + 0x64], xmm7, 0x2
    252b:      	vaddps	ymm2, ymm4, ymm2
    252f:      	vextractps	dword ptr [rdx + rbx + 0x64], xmm7, 0x3
    2537:      	vmovss	dword ptr [rdx + r9 + 0x68], xmm9
    253e:      	vextractps	dword ptr [rdx + rax + 0x68], xmm9, 0x1
    2546:      	mov	rsi, rax
    2549:      	vmulps	ymm1, ymm1, ymm5
    254d:      	vextractps	dword ptr [rdx + rdi + 0x68], xmm9, 0x2
    2555:      	vextractf128	xmm4, ymm9, 0x1
    255b:      	vextractps	dword ptr [rdx + r8 + 0x68], xmm9, 0x3
    2563:      	vmovss	dword ptr [rdx + r10 + 0x68], xmm4
    256a:      	vextractps	dword ptr [rdx + r15 + 0x68], xmm4, 0x1
    2572:      	vaddps	ymm1, ymm2, ymm1
    2576:      	mov	rax, r14
    2579:      	vextractps	dword ptr [rdx + r14 + 0x68], xmm4, 0x2
    2581:      	vextractps	dword ptr [rdx + rbx + 0x68], xmm4, 0x3
    2589:      	vsubps	ymm1, ymm3, ymm1
    258d:      	vmovss	dword ptr [rdx + r9 + 0x6c], xmm1
    2594:      	vextractps	dword ptr [rdx + rsi + 0x6c], xmm1, 0x1
    259c:      	vextractps	dword ptr [rdx + rdi + 0x6c], xmm1, 0x2
    25a4:      	vextractps	dword ptr [rdx + r8 + 0x6c], xmm1, 0x3
    25ac:      	vextractf128	xmm1, ymm1, 0x1
    25b2:      	vmovss	dword ptr [rdx + r10 + 0x6c], xmm1
    25b9:      	vextractps	dword ptr [rdx + r15 + 0x6c], xmm1, 0x1
    25c1:      	mov	r14, r15
    25c4:      	vextractps	dword ptr [rdx + rax + 0x6c], xmm1, 0x2
    25cc:      	vextractps	dword ptr [rdx + rbx + 0x6c], xmm1, 0x3
    25d4:      	mov	r15, rbx
    25d7:      	vmovss	xmm1, dword ptr [rcx + rbp + 0xfc]
    25e0:      	vmovss	xmm2, dword ptr [rcx + rbp + 0x70]
    25e6:      	vmovss	xmm3, dword ptr [rcx + rbp + 0x74]
    25ec:      	vmovss	xmm4, dword ptr [rcx + rbp + 0x78]
    25f2:      	vmovss	xmm5, dword ptr [rcx + rbp + 0x7c]
    25f8:      	vmovss	xmm6, dword ptr [rcx + rbp + 0xf0]
    2601:      	vmovss	xmm7, dword ptr [rcx + rbp + 0xf4]
    260a:      	vmovss	xmm8, dword ptr [rcx + rbp + 0xf8]
    2613:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0xfc], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    261e:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x70], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    2626:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x74], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    262e:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x78], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    2636:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x7c], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    263e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xf0], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    2649:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r13 + 0xf4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    2654:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0xf8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    265f:      	mov	rax, qword ptr [rsp + 0x40]
    2664:      	vmovss	xmm9, dword ptr [rcx + rax + 0xfc]
    266d:      	vmovss	xmm10, dword ptr [rcx + rax + 0x70]
    2673:      	vmovss	xmm11, dword ptr [rcx + rax + 0x74]
    2679:      	vmovss	xmm12, dword ptr [rcx + rax + 0x78]
    267f:      	vmovss	xmm13, dword ptr [rcx + rax + 0x7c]
    2685:      	vmovss	xmm14, dword ptr [rcx + rax + 0xf0]
    268e:      	vmovss	xmm15, dword ptr [rcx + rax + 0xf4]
    2697:      	vmovss	xmm0, dword ptr [rcx + rax + 0xf8]
    26a0:      	mov	rax, qword ptr [rsp + 0x78]
    26a5:      	mov	r8, qword ptr [rsp + 0x80]
    26ad:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r8 + 0xfc], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    26b8:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r8 + 0x70], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
    26c0:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r8 + 0x74], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
    26c8:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r8 + 0x78], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
    26d0:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r8 + 0x7c], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    26d8:      	vinsertps	xmm14, xmm14, dword ptr [rcx + r8 + 0xf0], 0x10 # xmm14 = xmm14[0],mem[0],xmm14[2,3]
    26e3:      	vinsertps	xmm15, xmm15, dword ptr [rcx + r8 + 0xf4], 0x10 # xmm15 = xmm15[0],mem[0],xmm15[2,3]
    26ee:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r8 + 0xf8], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    26f9:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r12 + 0xfc], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    2704:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r12 + 0x70], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    270c:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0x74], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    2714:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r12 + 0x78], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    271c:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r12 + 0x7c], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    2724:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r12 + 0xf0], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    272f:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r12 + 0xf4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    273a:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r12 + 0xf8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    2745:      	mov	r8, qword ptr [rsp + 0x50]
    274a:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r8 + 0xfc], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    2755:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r8 + 0x70], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
    275d:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r8 + 0x74], 0x20 # xmm11 = xmm11[0,1],mem[0],xmm11[3]
    2765:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r8 + 0x78], 0x20 # xmm12 = xmm12[0,1],mem[0],xmm12[3]
    276d:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r8 + 0x7c], 0x20 # xmm13 = xmm13[0,1],mem[0],xmm13[3]
    2775:      	vinsertps	xmm14, xmm14, dword ptr [rcx + r8 + 0xf0], 0x20 # xmm14 = xmm14[0,1],mem[0],xmm14[3]
    2780:      	vinsertps	xmm15, xmm15, dword ptr [rcx + r8 + 0xf4], 0x20 # xmm15 = xmm15[0,1],mem[0],xmm15[3]
    278b:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r8 + 0xf8], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    2796:      	mov	r8, qword ptr [rsp + 0x10]
    279b:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r8 + 0xfc], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    27a6:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r8 + 0x70], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    27ae:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r8 + 0x74], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    27b6:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r8 + 0x78], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    27be:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r8 + 0x7c], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    27c6:      	vmovaps	xmmword ptr [rsp + 0x90], xmm5
    27cf:      	vinsertps	xmm5, xmm6, dword ptr [rcx + r8 + 0xf0], 0x30 # xmm5 = xmm6[0,1,2],mem[0]
    27da:      	vmovaps	xmmword ptr [rsp + 0x80], xmm5
    27e3:      	vinsertps	xmm5, xmm7, dword ptr [rcx + r8 + 0xf4], 0x30 # xmm5 = xmm7[0,1,2],mem[0]
    27ee:      	vmovaps	xmmword ptr [rsp + 0x40], xmm5
    27f4:      	vinsertps	xmm5, xmm8, dword ptr [rcx + r8 + 0xf8], 0x30 # xmm5 = xmm8[0,1,2],mem[0]
    27ff:      	vmovaps	xmmword ptr [rsp + 0x50], xmm5
    2805:      	mov	r8, qword ptr [rsp + 0x18]
    280a:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r8 + 0xfc], 0x30 # xmm5 = xmm9[0,1,2],mem[0]
    2815:      	vinsertps	xmm7, xmm10, dword ptr [rcx + r8 + 0x70], 0x30 # xmm7 = xmm10[0,1,2],mem[0]
    281d:      	vinsertps	xmm8, xmm11, dword ptr [rcx + r8 + 0x74], 0x30 # xmm8 = xmm11[0,1,2],mem[0]
    2825:      	vinsertps	xmm9, xmm12, dword ptr [rcx + r8 + 0x78], 0x30 # xmm9 = xmm12[0,1,2],mem[0]
    282d:      	vinsertps	xmm10, xmm13, dword ptr [rcx + r8 + 0x7c], 0x30 # xmm10 = xmm13[0,1,2],mem[0]
    2835:      	vinsertps	xmm11, xmm14, dword ptr [rcx + r8 + 0xf0], 0x30 # xmm11 = xmm14[0,1,2],mem[0]
    2840:      	vinsertps	xmm12, xmm15, dword ptr [rcx + r8 + 0xf4], 0x30 # xmm12 = xmm15[0,1,2],mem[0]
    284b:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r8 + 0xf8], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    2856:      	vinsertf128	ymm6, ymm5, xmm1, 0x1
    285c:      	vinsertf128	ymm5, ymm7, xmm2, 0x1
    2862:      	vinsertf128	ymm2, ymm8, xmm3, 0x1
    2868:      	vmulps	ymm3, ymm6, ymm5
    286c:      	vinsertf128	ymm1, ymm9, xmm4, 0x1
    2872:      	vmulps	ymm9, ymm6, ymm2
    2876:      	vinsertf128	ymm7, ymm10, xmmword ptr [rsp + 0x90], 0x1
    2881:      	vmulps	ymm10, ymm6, ymm1
    2885:      	vinsertf128	ymm8, ymm11, xmmword ptr [rsp + 0x80], 0x1
    2890:      	vmulps	ymm11, ymm8, ymm7
    2894:      	vinsertf128	ymm4, ymm12, xmmword ptr [rsp + 0x40], 0x1
    289c:      	vaddps	ymm11, ymm11, ymm3
    28a0:      	vmulps	ymm12, ymm7, ymm4
    28a4:      	vinsertf128	ymm3, ymm0, xmmword ptr [rsp + 0x50], 0x1
    28ac:      	vmulps	ymm0, ymm7, ymm3
    28b0:      	vaddps	ymm9, ymm9, ymm12
    28b5:      	vaddps	ymm0, ymm10, ymm0
    28b9:      	vmulps	ymm10, ymm1, ymm4
    28bd:      	vmulps	ymm12, ymm2, ymm3
    28c1:      	vsubps	ymm10, ymm10, ymm12
    28c6:      	vmulps	ymm12, ymm5, ymm3
    28ca:      	vmulps	ymm13, ymm8, ymm1
    28ce:      	vsubps	ymm12, ymm12, ymm13
    28d3:      	vaddps	ymm11, ymm11, ymm10
    28d8:      	vmulps	ymm10, ymm8, ymm2
    28dc:      	vmulps	ymm13, ymm5, ymm4
    28e0:      	vsubps	ymm13, ymm10, ymm13
    28e5:      	vaddps	ymm10, ymm9, ymm12
    28ea:      	mov	rbx, qword ptr [rsp + 0x70]
    28ef:      	vmovss	dword ptr [rdx + rbx + 0x70], xmm11
    28f5:      	mov	r10, rsi
    28f8:      	vextractps	dword ptr [rdx + rsi + 0x70], xmm11, 0x1
    2900:      	vaddps	ymm9, ymm13, ymm0
    2904:      	vextractps	dword ptr [rdx + rdi + 0x70], xmm11, 0x2
    290c:      	mov	r9, qword ptr [rsp + 0x60]
    2911:      	vextractps	dword ptr [rdx + r9 + 0x70], xmm11, 0x3
    2919:      	vextractf128	xmm0, ymm11, 0x1
    291f:      	mov	r8, qword ptr [rsp + 0x28]
    2924:      	vmovss	dword ptr [rdx + r8 + 0x70], xmm0
    292b:      	vextractps	dword ptr [rdx + r14 + 0x70], xmm0, 0x1
    2933:      	vmulps	ymm6, ymm6, ymm7
    2937:      	mov	r11, qword ptr [rsp + 0x8]
    293c:      	vextractps	dword ptr [rdx + r11 + 0x70], xmm0, 0x2
    2944:      	vmulps	ymm5, ymm8, ymm5
    2948:      	vextractps	dword ptr [rdx + r15 + 0x70], xmm0, 0x3
    2950:      	vmovss	dword ptr [rdx + rbx + 0x74], xmm10
    2956:      	vextractps	dword ptr [rdx + r10 + 0x74], xmm10, 0x1
    295e:      	vaddps	ymm0, ymm5, ymmword ptr [rip] # 0x2966 <mag_hamilton_Quatf8_independent+0x2966>
		0000000000002962:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
    2966:      	vextractps	dword ptr [rdx + rdi + 0x74], xmm10, 0x2
    296e:      	vextractf128	xmm5, ymm10, 0x1
    2974:      	vextractps	dword ptr [rdx + r9 + 0x74], xmm10, 0x3
    297c:      	vmovss	dword ptr [rdx + r8 + 0x74], xmm5
    2983:      	vextractps	dword ptr [rdx + r14 + 0x74], xmm5, 0x1
    298b:      	vmulps	ymm2, ymm2, ymm4
    298f:      	vextractps	dword ptr [rdx + r11 + 0x74], xmm5, 0x2
    2997:      	vaddps	ymm0, ymm0, ymm2
    299b:      	vextractps	dword ptr [rdx + r15 + 0x74], xmm5, 0x3
    29a3:      	vmovss	dword ptr [rdx + rbx + 0x78], xmm9
    29a9:      	vextractps	dword ptr [rdx + r10 + 0x78], xmm9, 0x1
    29b1:      	vmulps	ymm1, ymm1, ymm3
    29b5:      	vextractps	dword ptr [rdx + rdi + 0x78], xmm9, 0x2
    29bd:      	vextractf128	xmm2, ymm9, 0x1
    29c3:      	vextractps	dword ptr [rdx + r9 + 0x78], xmm9, 0x3
    29cb:      	vmovss	dword ptr [rdx + r8 + 0x78], xmm2
    29d2:      	vextractps	dword ptr [rdx + r14 + 0x78], xmm2, 0x1
    29da:      	vaddps	ymm0, ymm0, ymm1
    29de:      	vextractps	dword ptr [rdx + r11 + 0x78], xmm2, 0x2
    29e6:      	vextractps	dword ptr [rdx + r15 + 0x78], xmm2, 0x3
    29ee:      	vsubps	ymm0, ymm6, ymm0
    29f2:      	vmovss	dword ptr [rdx + rbx + 0x7c], xmm0
    29f8:      	vextractps	dword ptr [rdx + r10 + 0x7c], xmm0, 0x1
    2a00:      	vextractps	dword ptr [rdx + rdi + 0x7c], xmm0, 0x2
    2a08:      	vextractps	dword ptr [rdx + r9 + 0x7c], xmm0, 0x3
    2a10:      	vextractf128	xmm0, ymm0, 0x1
    2a16:      	vmovss	dword ptr [rdx + r8 + 0x7c], xmm0
    2a1d:      	vextractps	dword ptr [rdx + r14 + 0x7c], xmm0, 0x1
    2a25:      	vextractps	dword ptr [rdx + r11 + 0x7c], xmm0, 0x2
    2a2d:      	vextractps	dword ptr [rdx + r15 + 0x7c], xmm0, 0x3
    2a35:      	add	rax, 0x8
    2a39:      	cmp	rax, qword ptr [rsp + 0x30]
    2a3e:      	jne	0x6e0 <mag_hamilton_Quatf8_independent+0x6e0>
    2a44:      	mov	r8, qword ptr [rsp + 0xa8]
    2a4c:      	cmp	r8, qword ptr [rsp + 0x30]
    2a51:      	je	0x659 <mag_hamilton_Quatf8_independent+0x659>
    2a57:      	jmp	0xaf <mag_hamilton_Quatf8_independent+0xaf>

0000000000000000 <dex_general_rotate_Quatf_independent>:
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
      39:      	je	0x1db <dex_general_rotate_Quatf_independent+0x1db>
      3f:      	mov	eax, 0x8
      44:      	vxorps	xmm0, xmm0, xmm0
      48:      	vbroadcastss	xmm1, dword ptr [rip] # 0x51 <dex_general_rotate_Quatf_independent+0x51>
		000000000000004d:  IMAGE_REL_AMD64_REL32	__real@80000000
      51:      	nop	word ptr cs:[rax + rax]
      60:      	vmovss	xmm6, dword ptr [rcx + 2*rax - 0x8]
      66:      	vmovss	xmm5, dword ptr [rcx + 2*rax - 0x10]
      6c:      	vmovss	xmm7, dword ptr [rcx + 2*rax - 0xc]
      72:      	vmovss	xmm3, dword ptr [rcx + 2*rax + 0xc]
      78:      	vmulss	xmm2, xmm5, xmm3
      7c:      	vmovss	xmm8, dword ptr [rcx + 2*rax]
      81:      	vmulss	xmm4, xmm8, xmm0
      85:      	vaddss	xmm2, xmm2, xmm4
      89:      	vmulss	xmm4, xmm7, xmm3
      8d:      	vmulss	xmm9, xmm8, xmm6
      91:      	vsubss	xmm4, xmm4, xmm9
      96:      	vmulss	xmm9, xmm6, xmm3
      9a:      	vmulss	xmm10, xmm8, xmm7
      9e:      	vaddss	xmm9, xmm9, xmm10
      a3:      	vmulss	xmm10, xmm3, xmm0
      a7:      	vmulss	xmm11, xmm8, xmm5
      ab:      	vsubss	xmm10, xmm10, xmm11
      b0:      	vmovsd	xmm11, qword ptr [rcx + 2*rax + 0x4]
      b6:      	vmulss	xmm12, xmm11, xmm6
      ba:      	vaddss	xmm2, xmm12, xmm2
      be:      	vmovshdup	xmm12, xmm11    # xmm12 = xmm11[1,1,3,3]
      c3:      	vmulss	xmm13, xmm12, xmm7
      c7:      	vsubss	xmm2, xmm2, xmm13
      cc:      	vmulss	xmm13, xmm11, xmm0
      d0:      	vaddss	xmm4, xmm13, xmm4
      d4:      	vmulss	xmm13, xmm12, xmm5
      d8:      	vaddss	xmm4, xmm13, xmm4
      dc:      	vmulss	xmm5, xmm11, xmm5
      e0:      	vsubss	xmm5, xmm9, xmm5
      e4:      	vmulss	xmm9, xmm12, xmm0
      e8:      	vaddss	xmm5, xmm9, xmm5
      ec:      	vmulss	xmm7, xmm11, xmm7
      f0:      	vsubss	xmm7, xmm10, xmm7
      f4:      	vmulss	xmm6, xmm12, xmm6
      f8:      	vsubss	xmm6, xmm7, xmm6
      fc:      	vxorps	xmm7, xmm8, xmm1
     100:      	vmovlhps	xmm8, xmm8, xmm11       # xmm8 = xmm8[0],xmm11[0]
     105:      	vshufps	xmm8, xmm8, xmm11, 0xd8 # xmm8 = xmm8[0,2],xmm11[1,3]
     10b:      	vinsertps	xmm8, xmm8, xmm3, 0x30 # xmm8 = xmm8[0,1,2],xmm3[0]
     111:      	vmulps	xmm8, xmm8, xmmword ptr [rcx + 2*rax]
     116:      	vshufps	xmm9, xmm8, xmm8, 0xff  # xmm9 = xmm8[3,3,3,3]
     11c:      	vmovshdup	xmm10, xmm8     # xmm10 = xmm8[1,1,3,3]
     121:      	vaddss	xmm10, xmm8, xmm10
     126:      	vshufpd	xmm8, xmm8, xmm8, 0x1   # xmm8 = xmm8[1,0]
     12c:      	vaddss	xmm8, xmm8, xmm10
     131:      	vbroadcastss	xmm8, xmm8
     136:      	vaddps	xmm8, xmm9, xmm8
     13b:      	vxorps	xmm9, xmm11, xmm1
     13f:      	vmovlhps	xmm7, xmm7, xmm9        # xmm7 = xmm7[0],xmm9[0]
     144:      	vshufps	xmm7, xmm7, xmm9, 0xd8  # xmm7 = xmm7[0,2],xmm9[1,3]
     14a:      	vinsertps	xmm3, xmm7, xmm3, 0x30 # xmm3 = xmm7[0,1,2],xmm3[0]
     150:      	vdivps	xmm3, xmm3, xmm8
     155:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     159:      	vshufpd	xmm8, xmm3, xmm3, 0x1   # xmm8 = xmm3[1,0]
     15e:      	vshufps	xmm9, xmm3, xmm3, 0xff  # xmm9 = xmm3[3,3,3,3]
     163:      	vmulss	xmm10, xmm6, xmm3
     167:      	vmulss	xmm11, xmm9, xmm2
     16b:      	vaddss	xmm10, xmm10, xmm11
     170:      	vmulss	xmm11, xmm8, xmm4
     174:      	vaddss	xmm10, xmm11, xmm10
     179:      	vmulss	xmm11, xmm5, xmm7
     17d:      	vsubss	xmm10, xmm10, xmm11
     182:      	vmulss	xmm11, xmm6, xmm7
     186:      	vmulss	xmm12, xmm8, xmm2
     18a:      	vsubss	xmm11, xmm11, xmm12
     18f:      	vmulss	xmm12, xmm9, xmm4
     193:      	vaddss	xmm11, xmm12, xmm11
     198:      	vmulss	xmm12, xmm5, xmm3
     19c:      	vaddss	xmm11, xmm12, xmm11
     1a1:      	vmulss	xmm6, xmm8, xmm6
     1a5:      	vmulss	xmm2, xmm2, xmm7
     1a9:      	vaddss	xmm2, xmm6, xmm2
     1ad:      	vmulss	xmm3, xmm4, xmm3
     1b1:      	vsubss	xmm2, xmm2, xmm3
     1b5:      	vmulss	xmm3, xmm9, xmm5
     1b9:      	vaddss	xmm2, xmm3, xmm2
     1bd:      	vmovss	dword ptr [rdx + rax - 0x8], xmm10
     1c3:      	vmovss	dword ptr [rdx + rax - 0x4], xmm11
     1c9:      	vmovss	dword ptr [rdx + rax], xmm2
     1ce:      	add	rax, 0x10
     1d2:      	dec	r8
     1d5:      	jne	0x60 <dex_general_rotate_Quatf_independent+0x60>
     1db:      	vmovaps	xmm6, xmmword ptr [rsp]
     1e0:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     1e6:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     1ec:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     1f2:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     1f8:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     1fe:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     204:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     20a:      	add	rsp, 0x88
     211:      	ret

0000000000000000 <mag_general_rotate_Quatf_independent>:
       0:      	sub	rsp, 0x228
       7:      	vmovaps	xmmword ptr [rsp + 0x210], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x200], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x1f0], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0x1e0], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0x1d0], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0x1c0], xmm10
      3d:      	vmovaps	xmmword ptr [rsp + 0x1b0], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0x1a0], xmm8
      4f:      	vmovaps	xmmword ptr [rsp + 0x190], xmm7
      58:      	vmovaps	xmmword ptr [rsp + 0x180], xmm6
      61:      	test	r8, r8
      64:      	je	0x238 <mag_general_rotate_Quatf_independent+0x238>
      6a:      	cmp	r8, 0x8
      6e:      	jb	0x94 <mag_general_rotate_Quatf_independent+0x94>
      70:      	mov	rax, r8
      73:      	shl	rax, 0x5
      77:      	add	rax, rcx
      7a:      	cmp	rdx, rax
      7d:      	jae	0x29d <mag_general_rotate_Quatf_independent+0x29d>
      83:      	lea	rax, [r8 + 2*r8]
      87:      	lea	rax, [rdx + 4*rax]
      8b:      	cmp	rcx, rax
      8e:      	jae	0x29d <mag_general_rotate_Quatf_independent+0x29d>
      94:      	xor	eax, eax
      96:      	mov	r9, rax
      99:      	shl	r9, 0x5
      9d:      	add	rcx, r9
      a0:      	add	rcx, 0x1c
      a4:      	lea	r9, [rax + 2*rax]
      a8:      	lea	rdx, [rdx + 4*r9]
      ac:      	add	rdx, 0x8
      b0:      	sub	r8, rax
      b3:      	vxorps	xmm0, xmm0, xmm0
      b7:      	vbroadcastss	xmm1, dword ptr [rip] # 0xc0 <mag_general_rotate_Quatf_independent+0xc0>
		00000000000000bc:  IMAGE_REL_AMD64_REL32	__real@80000000
      c0:      	vxorps	xmm2, xmm2, xmm2
      c4:      	nop	word ptr cs:[rax + rax]
      d0:      	vmovss	xmm5, dword ptr [rcx - 0x14]
      d5:      	vbroadcastss	xmm3, dword ptr [rcx]
      da:      	vmulss	xmm7, xmm5, xmm3
      de:      	vmovss	xmm4, dword ptr [rcx - 0x4]
      e3:      	vmulss	xmm8, xmm4, xmm0
      e7:      	vmovsd	xmm9, qword ptr [rcx - 0x1c]
      ec:      	vmulps	xmm10, xmm9, xmm3
      f0:      	vmovsd	xmm6, qword ptr [rcx - 0xc]
      f5:      	vmulps	xmm11, xmm6, xmm2
      f9:      	vbroadcastss	xmm12, xmm9
      fe:      	vblendps	xmm12, xmm12, xmm5, 0x1 # xmm12 = xmm5[0],xmm12[1,2,3]
     104:      	vmovsd	xmm13, qword ptr [rcx - 0x8]
     109:      	vaddss	xmm7, xmm8, xmm7
     10d:      	vmulps	xmm8, xmm12, xmm13
     112:      	vinsertps	xmm12, xmm12, xmm9, 0x50 # xmm12 = xmm12[0],xmm9[1],xmm12[2,3]
     118:      	vshufps	xmm12, xmm12, xmm12, 0xe1 # xmm12 = xmm12[1,0,2,3]
     11e:      	vaddps	xmm10, xmm10, xmm11
     123:      	vinsertps	xmm11, xmm6, xmm13, 0x50 # xmm11 = xmm6[0],xmm13[1],xmm6[2,3]
     129:      	vshufps	xmm11, xmm11, xmm11, 0xe1 # xmm11 = xmm11[1,0,2,3]
     12f:      	vmulps	xmm11, xmm12, xmm11
     134:      	vsubps	xmm8, xmm8, xmm11
     139:      	vmovshdup	xmm11, xmm9     # xmm11 = xmm9[1,1,3,3]
     13e:      	vmulss	xmm12, xmm11, xmm6
     142:      	vmovshdup	xmm13, xmm6     # xmm13 = xmm6[1,1,3,3]
     146:      	vmulss	xmm14, xmm9, xmm13
     14b:      	vsubss	xmm12, xmm12, xmm14
     150:      	vaddss	xmm7, xmm12, xmm7
     154:      	vmulss	xmm9, xmm9, xmm6
     158:      	vaddss	xmm9, xmm9, xmm0
     15c:      	vmulss	xmm11, xmm11, xmm13
     161:      	vaddss	xmm9, xmm9, xmm11
     166:      	vmulss	xmm11, xmm6, xmm6
     16a:      	vmulss	xmm12, xmm13, xmm13
     16f:      	vaddss	xmm11, xmm11, xmm12
     174:      	vmulss	xmm12, xmm3, xmm0
     178:      	vmulss	xmm5, xmm5, xmm4
     17c:      	vaddss	xmm5, xmm9, xmm5
     180:      	vmulss	xmm9, xmm4, xmm4
     184:      	vaddss	xmm9, xmm11, xmm9
     189:      	vmulss	xmm11, xmm3, xmm3
     18d:      	vxorps	xmm4, xmm4, xmm1
     191:      	vxorps	xmm6, xmm6, xmm1
     195:      	vaddss	xmm9, xmm11, xmm9
     19a:      	vbroadcastss	xmm11, xmm9
     19f:      	vaddps	xmm8, xmm10, xmm8
     1a4:      	vdivps	xmm6, xmm6, xmm11
     1a9:      	vdivss	xmm4, xmm4, xmm9
     1ae:      	vdivss	xmm3, xmm3, xmm9
     1b3:      	vsubss	xmm5, xmm12, xmm5
     1b7:      	vmulss	xmm9, xmm5, xmm4
     1bb:      	vmulss	xmm10, xmm7, xmm3
     1bf:      	vmovshdup	xmm11, xmm8     # xmm11 = xmm8[1,1,3,3]
     1c4:      	vaddss	xmm9, xmm9, xmm10
     1c9:      	vinsertps	xmm10, xmm11, xmm7, 0x10 # xmm10 = xmm11[0],xmm7[0],xmm11[2,3]
     1cf:      	vunpcklps	xmm12, xmm4, xmm6 # xmm12 = xmm4[0],xmm6[0],xmm4[1],xmm6[1]
     1d3:      	vmulps	xmm10, xmm10, xmm12
     1d8:      	vunpcklps	xmm7, xmm7, xmm8 # xmm7 = xmm7[0],xmm8[0],xmm7[1],xmm8[1]
     1dd:      	vblendps	xmm4, xmm4, xmm6, 0x2   # xmm4 = xmm4[0],xmm6[1],xmm4[2,3]
     1e3:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     1e8:      	vmulps	xmm4, xmm7, xmm4
     1ec:      	vbroadcastss	xmm5, xmm5
     1f1:      	vmulps	xmm5, xmm5, xmm6
     1f5:      	vbroadcastss	xmm3, xmm3
     1fa:      	vmulps	xmm3, xmm8, xmm3
     1fe:      	vaddps	xmm3, xmm5, xmm3
     202:      	vsubps	xmm4, xmm10, xmm4
     206:      	vaddps	xmm3, xmm3, xmm4
     20a:      	vmulss	xmm4, xmm11, xmm6
     20e:      	vmovshdup	xmm5, xmm6      # xmm5 = xmm6[1,1,3,3]
     212:      	vmulss	xmm5, xmm8, xmm5
     216:      	vsubss	xmm4, xmm5, xmm4
     21a:      	vaddss	xmm4, xmm9, xmm4
     21e:      	vmovlps	qword ptr [rdx - 0x8], xmm3
     223:      	vmovss	dword ptr [rdx], xmm4
     227:      	add	rcx, 0x20
     22b:      	add	rdx, 0xc
     22f:      	dec	r8
     232:      	jne	0xd0 <mag_general_rotate_Quatf_independent+0xd0>
     238:      	vmovaps	xmm6, xmmword ptr [rsp + 0x180]
     241:      	vmovaps	xmm7, xmmword ptr [rsp + 0x190]
     24a:      	vmovaps	xmm8, xmmword ptr [rsp + 0x1a0]
     253:      	vmovaps	xmm9, xmmword ptr [rsp + 0x1b0]
     25c:      	vmovaps	xmm10, xmmword ptr [rsp + 0x1c0]
     265:      	vmovaps	xmm11, xmmword ptr [rsp + 0x1d0]
     26e:      	vmovaps	xmm12, xmmword ptr [rsp + 0x1e0]
     277:      	vmovaps	xmm13, xmmword ptr [rsp + 0x1f0]
     280:      	vmovaps	xmm14, xmmword ptr [rsp + 0x200]
     289:      	vmovaps	xmm15, xmmword ptr [rsp + 0x210]
     292:      	add	rsp, 0x228
     299:      	vzeroupper
     29c:      	ret
     29d:      	mov	rax, r8
     2a0:      	and	rax, -0x8
     2a4:      	vbroadcastss	ymm0, dword ptr [rip] # 0x2ad <mag_general_rotate_Quatf_independent+0x2ad>
		00000000000002a9:  IMAGE_REL_AMD64_REL32	__real@80000000
     2ad:      	vmovups	ymmword ptr [rsp + 0x80], ymm0
     2b6:      	mov	r9, rax
     2b9:      	mov	r10, rdx
     2bc:      	mov	r11, rcx
     2bf:      	nop
     2c0:      	vmovups	ymm0, ymmword ptr [r11 + 0x60]
     2c6:      	vmovups	ymmword ptr [rsp + 0x120], ymm0
     2cf:      	vmovups	ymm0, ymmword ptr [r11 + 0x40]
     2d5:      	vmovups	ymmword ptr [rsp + 0x40], ymm0
     2db:      	vmovups	ymm0, ymmword ptr [r11 + 0x20]
     2e1:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     2e7:      	vmovups	xmm1, xmmword ptr [r11 + 0xa0]
     2f0:      	vmovups	xmm5, xmmword ptr [r11 + 0x80]
     2f9:      	vmovups	xmm10, xmmword ptr [r11 + 0xc0]
     302:      	vunpcklps	xmm0, xmm5, xmm1 # xmm0 = xmm5[0],xmm1[0],xmm5[1],xmm1[1]
     306:      	vmovups	xmm11, xmmword ptr [r11 + 0xe0]
     30f:      	vmovlhps	xmm6, xmm11, xmm10      # xmm6 = xmm11[0],xmm10[0]
     314:      	vmovups	xmm7, xmmword ptr [r11]
     319:      	vinsertf128	ymm8, ymm0, xmm0, 0x1
     31f:      	vmovups	xmm9, xmmword ptr [r11 + 0x20]
     325:      	vmovups	xmm15, xmmword ptr [r11 + 0x40]
     32b:      	vmovups	xmm0, xmmword ptr [r11 + 0x60]
     331:      	vshufps	xmm6, xmm6, xmm6, 0x24  # xmm6 = xmm6[0,1,2,0]
     336:      	vmovlhps	xmm12, xmm0, xmm15      # xmm12 = xmm0[0],xmm15[0]
     33b:      	vunpcklps	xmm13, xmm7, xmm9 # xmm13 = xmm7[0],xmm9[0],xmm7[1],xmm9[1]
     340:      	vshufps	xmm2, xmm13, xmm12, 0x24 # xmm2 = xmm13[0,1],xmm12[2,0]
     346:      	vmovups	ymmword ptr [rsp], ymm2
     34b:      	vinsertf128	ymm6, ymm0, xmm6, 0x1
     351:      	vunpcklps	xmm12, xmm10, xmm11 # xmm12 = xmm10[0],xmm11[0],xmm10[1],xmm11[1]
     356:      	vinsertf128	ymm12, ymm0, xmm12, 0x1
     35c:      	vinsertps	xmm13, xmm1, xmm5, 0x4c # xmm13 = xmm5[1],xmm1[1],zero,zero
     362:      	vblendps	ymm6, ymm8, ymm6, 0xc0  # ymm6 = ymm8[0,1,2,3,4,5],ymm6[6,7]
     368:      	vinsertf128	ymm8, ymm0, xmm13, 0x1
     36e:      	vblendps	ymm3, ymm8, ymm12, 0xc0 # ymm3 = ymm8[0,1,2,3,4,5],ymm12[6,7]
     374:      	vunpcklps	xmm8, xmm15, xmm0 # xmm8 = xmm15[0],xmm0[0],xmm15[1],xmm0[1]
     378:      	vinsertps	xmm12, xmm9, xmm7, 0x4c # xmm12 = xmm7[1],xmm9[1],zero,zero
     37e:      	vblendps	xmm2, xmm8, xmm12, 0x3  # xmm2 = xmm12[0,1],xmm8[2,3]
     384:      	vmovups	ymm8, ymmword ptr [r11]
     389:      	vinsertps	xmm10, xmm10, xmm11, 0xb3 # xmm10 = zero,zero,xmm10[2],xmm11[2]
     38f:      	vmovups	ymm12, ymmword ptr [r11 + 0xa0]
     398:      	vunpckhps	xmm1, xmm5, xmm1 # xmm1 = xmm5[2],xmm1[2],xmm5[3],xmm1[3]
     39c:      	vmovups	ymm13, ymmword ptr [r11 + 0x80]
     3a5:      	vinsertf128	ymm5, ymm0, xmm10, 0x1
     3ab:      	vinsertf128	ymm1, ymm0, xmm1, 0x1
     3b1:      	vblendps	ymm5, ymm1, ymm5, 0xc0  # ymm5 = ymm1[0,1,2,3,4,5],ymm5[6,7]
     3b7:      	vmovups	ymm14, ymmword ptr [r11 + 0xc0]
     3c0:      	vinsertps	xmm0, xmm15, xmm0, 0xb3 # xmm0 = zero,zero,xmm15[2],xmm0[2]
     3c6:      	vmovups	ymm15, ymmword ptr [r11 + 0xe0]
     3cf:      	vunpckhps	xmm1, xmm7, xmm9 # xmm1 = xmm7[2],xmm9[2],xmm7[3],xmm9[3]
     3d4:      	vblendps	xmm0, xmm0, xmm1, 0x3   # xmm0 = xmm1[0,1],xmm0[2,3]
     3da:      	vunpcklpd	ymm7, ymm15, ymm14 # ymm7 = ymm15[0],ymm14[0],ymm15[2],ymm14[2]
     3df:      	vblendps	ymm4, ymm3, ymm2, 0xf   # ymm4 = ymm2[0,1,2,3],ymm3[4,5,6,7]
     3e5:      	vunpcklps	ymm2, ymm13, ymm12 # ymm2 = ymm13[0],ymm12[0],ymm13[1],ymm12[1],ymm13[4],ymm12[4],ymm13[5],ymm12[5]
     3ea:      	vshufps	ymm2, ymm2, ymm7, 0x24  # ymm2 = ymm2[0,1],ymm7[2,0],ymm2[4,5],ymm7[6,4]
     3ef:      	vmovups	ymm10, ymmword ptr [rsp + 0x20]
     3f5:      	vunpcklps	ymm3, ymm8, ymm10 # ymm3 = ymm8[0],ymm10[0],ymm8[1],ymm10[1],ymm8[4],ymm10[4],ymm8[5],ymm10[5]
     3fa:      	vblendps	ymm0, ymm5, ymm0, 0xf   # ymm0 = ymm0[0,1,2,3],ymm5[4,5,6,7]
     400:      	vmovups	ymmword ptr [rsp + 0x60], ymm0
     406:      	vextractf128	xmm0, ymm3, 0x1
     40c:      	vmovups	ymm5, ymmword ptr [rsp + 0x120]
     415:      	vmovups	ymm11, ymmword ptr [rsp + 0x40]
     41b:      	vunpcklps	ymm3, ymm11, ymm5 # ymm3 = ymm11[0],ymm5[0],ymm11[1],ymm5[1],ymm11[4],ymm5[4],ymm11[5],ymm5[5]
     41f:      	vpermpd	ymm3, ymm3, 0xaa        # ymm3 = ymm3[2,2,2,2]
     425:      	vblendps	xmm3, xmm3, xmm0, 0x3   # xmm3 = xmm0[0,1],xmm3[2,3]
     42b:      	vunpcklps	ymm0, ymm14, ymm15 # ymm0 = ymm14[0],ymm15[0],ymm14[1],ymm15[1],ymm14[4],ymm15[4],ymm14[5],ymm15[5]
     430:      	vshufps	ymm7, ymm12, ymm13, 0x11 # ymm7 = ymm12[1,0],ymm13[1,0],ymm12[5,4],ymm13[5,4]
     436:      	vshufps	ymm9, ymm7, ymm0, 0xe2  # ymm9 = ymm7[2,0],ymm0[2,3],ymm7[6,4],ymm0[6,7]
     43b:      	vblendps	ymm1, ymm6, ymmword ptr [rsp], 0xf # ymm1 = mem[0,1,2,3],ymm6[4,5,6,7]
     442:      	vshufps	ymm6, ymm10, ymm8, 0x11 # ymm6 = ymm10[1,0],ymm8[1,0],ymm10[5,4],ymm8[5,4]
     448:      	vmovaps	ymm0, ymm10
     44c:      	vextractf128	xmm7, ymm6, 0x1
     452:      	vshufps	ymm10, ymm5, ymm11, 0x11 # ymm10 = ymm5[1,0],ymm11[1,0],ymm5[5,4],ymm11[5,4]
     458:      	vmovaps	ymm6, ymm5
     45c:      	vblendps	ymm5, ymm2, ymm3, 0xf   # ymm5 = ymm3[0,1,2,3],ymm2[4,5,6,7]
     462:      	vshufps	ymm2, ymm10, ymm10, 0xe2 # ymm2 = ymm10[2,0,2,3,6,4,6,7]
     468:      	vpermpd	ymm2, ymm2, 0xaa        # ymm2 = ymm2[2,2,2,2]
     46e:      	vunpckhpd	ymm3, ymm15, ymm14 # ymm3 = ymm15[1],ymm14[1],ymm15[3],ymm14[3]
     473:      	vshufps	xmm2, xmm7, xmm2, 0xe2  # xmm2 = xmm7[2,0],xmm2[2,3]
     478:      	vunpckhps	ymm7, ymm13, ymm12 # ymm7 = ymm13[2],ymm12[2],ymm13[3],ymm12[3],ymm13[6],ymm12[6],ymm13[7],ymm12[7]
     47d:      	vshufps	ymm3, ymm7, ymm3, 0x24  # ymm3 = ymm7[0,1],ymm3[2,0],ymm7[4,5],ymm3[6,4]
     482:      	vunpckhps	ymm7, ymm8, ymm0 # ymm7 = ymm8[2],ymm0[2],ymm8[3],ymm0[3],ymm8[6],ymm0[6],ymm8[7],ymm0[7]
     486:      	vextractf128	xmm7, ymm7, 0x1
     48c:      	vunpckhps	ymm10, ymm11, ymm6 # ymm10 = ymm11[2],ymm6[2],ymm11[3],ymm6[3],ymm11[6],ymm6[6],ymm11[7],ymm6[7]
     490:      	vpermpd	ymm10, ymm10, 0xaa      # ymm10 = ymm10[2,2,2,2]
     496:      	vblendps	xmm7, xmm10, xmm7, 0x3  # xmm7 = xmm7[0,1],xmm10[2,3]
     49c:      	vblendps	ymm7, ymm3, ymm7, 0xf   # ymm7 = ymm7[0,1,2,3],ymm3[4,5,6,7]
     4a2:      	vunpckhps	ymm3, ymm14, ymm15 # ymm3 = ymm14[2],ymm15[2],ymm14[3],ymm15[3],ymm14[6],ymm15[6],ymm14[7],ymm15[7]
     4a7:      	vshufps	ymm10, ymm12, ymm13, 0x33 # ymm10 = ymm12[3,0],ymm13[3,0],ymm12[7,4],ymm13[7,4]
     4ad:      	vshufps	ymm3, ymm10, ymm3, 0xe2 # ymm3 = ymm10[2,0],ymm3[2,3],ymm10[6,4],ymm3[6,7]
     4b2:      	vblendps	ymm10, ymm9, ymm2, 0xf  # ymm10 = ymm2[0,1,2,3],ymm9[4,5,6,7]
     4b8:      	vshufps	ymm2, ymm0, ymm8, 0x33  # ymm2 = ymm0[3,0],ymm8[3,0],ymm0[7,4],ymm8[7,4]
     4be:      	vextractf128	xmm2, ymm2, 0x1
     4c4:      	vshufps	ymm9, ymm6, ymm11, 0x33 # ymm9 = ymm6[3,0],ymm11[3,0],ymm6[7,4],ymm11[7,4]
     4ca:      	vshufps	ymm9, ymm9, ymm9, 0xe2  # ymm9 = ymm9[2,0,2,3,6,4,6,7]
     4d0:      	vpermpd	ymm9, ymm9, 0xaa        # ymm9 = ymm9[2,2,2,2]
     4d6:      	vshufps	xmm2, xmm2, xmm9, 0xe2  # xmm2 = xmm2[2,0],xmm9[2,3]
     4dc:      	vblendps	ymm11, ymm3, ymm2, 0xf  # ymm11 = ymm2[0,1,2,3],ymm3[4,5,6,7]
     4e2:      	vmulps	ymm2, ymm11, ymm1
     4e6:      	vxorps	xmm0, xmm0, xmm0
     4ea:      	vmulps	ymm3, ymm5, ymm0
     4ee:      	vaddps	ymm2, ymm2, ymm3
     4f2:      	vmulps	ymm3, ymm11, ymm4
     4f6:      	vmulps	ymm9, ymm10, ymm0
     4fa:      	vaddps	ymm0, ymm9, ymm3
     4fe:      	vmovups	ymmword ptr [rsp + 0xc0], ymm0
     507:      	vmovups	ymm0, ymmword ptr [rsp + 0x60]
     50d:      	vmulps	ymm3, ymm11, ymm0
     511:      	vmulps	ymm9, ymm7, ymmword ptr [rip] # 0x519 <mag_general_rotate_Quatf_independent+0x519>
		0000000000000515:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
     519:      	vaddps	ymm3, ymm9, ymm3
     51d:      	vmovups	ymmword ptr [rsp + 0x140], ymm3
     526:      	vmulps	ymm3, ymm10, ymm0
     52a:      	vmulps	ymm9, ymm4, ymm7
     52e:      	vsubps	ymm3, ymm3, ymm9
     533:      	vaddps	ymm2, ymm2, ymm3
     537:      	vmovups	ymmword ptr [rsp], ymm2
     53c:      	vmulps	ymm2, ymm1, ymm7
     540:      	vmovups	ymmword ptr [rsp + 0x160], ymm5
     549:      	vmulps	ymm3, ymm0, ymm5
     54d:      	vsubps	ymm0, ymm2, ymm3
     551:      	vmovups	ymmword ptr [rsp + 0xa0], ymm0
     55a:      	vmulps	ymm2, ymm4, ymm5
     55e:      	vmulps	ymm3, ymm10, ymm1
     562:      	vsubps	ymm0, ymm2, ymm3
     566:      	vmovups	ymmword ptr [rsp + 0xe0], ymm0
     56f:      	vmulps	ymm0, ymm1, ymm5
     573:      	vaddps	ymm0, ymm0, ymmword ptr [rip] # 0x57b <mag_general_rotate_Quatf_independent+0x57b>
		0000000000000577:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
     57b:      	vmulps	ymm1, ymm10, ymm4
     57f:      	vaddps	ymm0, ymm0, ymm1
     583:      	vmovups	ymmword ptr [rsp + 0x100], ymm0
     58c:      	vmulps	ymm0, ymm12, ymm12
     591:      	vmulps	ymm13, ymm13, ymm13
     596:      	vmulps	ymm14, ymm14, ymm14
     59b:      	vmulps	ymm15, ymm15, ymm15
     5a0:      	vunpcklpd	ymm1, ymm15, ymm14 # ymm1 = ymm15[0],ymm14[0],ymm15[2],ymm14[2]
     5a5:      	vunpcklps	ymm2, ymm13, ymm0 # ymm2 = ymm13[0],ymm0[0],ymm13[1],ymm0[1],ymm13[4],ymm0[4],ymm13[5],ymm0[5]
     5a9:      	vshufps	ymm1, ymm2, ymm1, 0x24  # ymm1 = ymm2[0,1],ymm1[2,0],ymm2[4,5],ymm1[6,4]
     5ae:      	vmulps	ymm12, ymm6, ymm6
     5b2:      	vmovups	ymm2, ymmword ptr [rsp + 0x40]
     5b8:      	vmulps	ymm3, ymm2, ymm2
     5bc:      	vmovups	ymm2, ymmword ptr [rsp + 0x20]
     5c2:      	vmulps	ymm4, ymm2, ymm2
     5c6:      	vmulps	ymm8, ymm8, ymm8
     5cb:      	vunpcklps	ymm2, ymm8, ymm4 # ymm2 = ymm8[0],ymm4[0],ymm8[1],ymm4[1],ymm8[4],ymm4[4],ymm8[5],ymm4[5]
     5cf:      	vextractf128	xmm2, ymm2, 0x1
     5d5:      	vunpcklps	ymm9, ymm3, ymm12 # ymm9 = ymm3[0],ymm12[0],ymm3[1],ymm12[1],ymm3[4],ymm12[4],ymm3[5],ymm12[5]
     5da:      	vpermpd	ymm9, ymm9, 0xaa        # ymm9 = ymm9[2,2,2,2]
     5e0:      	vblendps	xmm2, xmm9, xmm2, 0x3   # xmm2 = xmm2[0,1],xmm9[2,3]
     5e6:      	vblendps	ymm2, ymm1, ymm2, 0xf   # ymm2 = ymm2[0,1,2,3],ymm1[4,5,6,7]
     5ec:      	vmovups	ymm1, ymmword ptr [rsp + 0xa0]
     5f5:      	vaddps	ymm1, ymm1, ymmword ptr [rsp + 0xc0]
     5fe:      	vunpcklps	ymm9, ymm14, ymm15 # ymm9 = ymm14[0],ymm15[0],ymm14[1],ymm15[1],ymm14[4],ymm15[4],ymm14[5],ymm15[5]
     603:      	vshufps	ymm5, ymm0, ymm13, 0x11 # ymm5 = ymm0[1,0],ymm13[1,0],ymm0[5,4],ymm13[5,4]
     609:      	vshufps	ymm5, ymm5, ymm9, 0xe2  # ymm5 = ymm5[2,0],ymm9[2,3],ymm5[6,4],ymm9[6,7]
     60f:      	vshufps	ymm9, ymm4, ymm8, 0x11  # ymm9 = ymm4[1,0],ymm8[1,0],ymm4[5,4],ymm8[5,4]
     615:      	vextractf128	xmm9, ymm9, 0x1
     61b:      	vshufps	ymm6, ymm12, ymm3, 0x11 # ymm6 = ymm12[1,0],ymm3[1,0],ymm12[5,4],ymm3[5,4]
     620:      	vshufps	ymm6, ymm6, ymm6, 0xe2  # ymm6 = ymm6[2,0,2,3,6,4,6,7]
     625:      	vpermpd	ymm6, ymm6, 0xaa        # ymm6 = ymm6[2,2,2,2]
     62b:      	vshufps	xmm6, xmm9, xmm6, 0xe2  # xmm6 = xmm9[2,0],xmm6[2,3]
     630:      	vblendps	ymm5, ymm5, ymm6, 0xf   # ymm5 = ymm6[0,1,2,3],ymm5[4,5,6,7]
     636:      	vaddps	ymm5, ymm2, ymm5
     63a:      	vunpckhpd	ymm2, ymm15, ymm14 # ymm2 = ymm15[1],ymm14[1],ymm15[3],ymm14[3]
     63f:      	vunpckhps	ymm6, ymm13, ymm0 # ymm6 = ymm13[2],ymm0[2],ymm13[3],ymm0[3],ymm13[6],ymm0[6],ymm13[7],ymm0[7]
     643:      	vshufps	ymm6, ymm6, ymm2, 0x24  # ymm6 = ymm6[0,1],ymm2[2,0],ymm6[4,5],ymm2[6,4]
     648:      	vunpckhps	ymm2, ymm8, ymm4 # ymm2 = ymm8[2],ymm4[2],ymm8[3],ymm4[3],ymm8[6],ymm4[6],ymm8[7],ymm4[7]
     64c:      	vextractf128	xmm2, ymm2, 0x1
     652:      	vunpckhps	ymm9, ymm3, ymm12 # ymm9 = ymm3[2],ymm12[2],ymm3[3],ymm12[3],ymm3[6],ymm12[6],ymm3[7],ymm12[7]
     657:      	vpermpd	ymm9, ymm9, 0xaa        # ymm9 = ymm9[2,2,2,2]
     65d:      	vblendps	xmm9, xmm9, xmm2, 0x3   # xmm9 = xmm2[0,1],xmm9[2,3]
     663:      	vmovups	ymm2, ymmword ptr [rsp + 0xe0]
     66c:      	vaddps	ymm2, ymm2, ymmword ptr [rsp + 0x140]
     675:      	vblendps	ymm6, ymm6, ymm9, 0xf   # ymm6 = ymm9[0,1,2,3],ymm6[4,5,6,7]
     67b:      	vunpckhps	ymm9, ymm14, ymm15 # ymm9 = ymm14[2],ymm15[2],ymm14[3],ymm15[3],ymm14[6],ymm15[6],ymm14[7],ymm15[7]
     680:      	vshufps	ymm0, ymm0, ymm13, 0x33 # ymm0 = ymm0[3,0],ymm13[3,0],ymm0[7,4],ymm13[7,4]
     686:      	vaddps	ymm5, ymm5, ymm6
     68a:      	vshufps	ymm0, ymm0, ymm9, 0xe2  # ymm0 = ymm0[2,0],ymm9[2,3],ymm0[6,4],ymm9[6,7]
     690:      	vshufps	ymm4, ymm4, ymm8, 0x33  # ymm4 = ymm4[3,0],ymm8[3,0],ymm4[7,4],ymm8[7,4]
     696:      	vmulps	ymm6, ymm7, ymmword ptr [rsp + 0x60]
     69c:      	vaddps	ymm6, ymm6, ymmword ptr [rsp + 0x100]
     6a5:      	vshufps	ymm3, ymm12, ymm3, 0x33 # ymm3 = ymm12[3,0],ymm3[3,0],ymm12[7,4],ymm3[7,4]
     6aa:      	vextractf128	xmm4, ymm4, 0x1
     6b0:      	vshufps	ymm3, ymm3, ymm3, 0xe2  # ymm3 = ymm3[2,0,2,3,6,4,6,7]
     6b5:      	vpermpd	ymm3, ymm3, 0xaa        # ymm3 = ymm3[2,2,2,2]
     6bb:      	vshufps	xmm3, xmm4, xmm3, 0xe2  # xmm3 = xmm4[2,0],xmm3[2,3]
     6c0:      	vmovups	ymm8, ymmword ptr [rsp + 0x80]
     6c9:      	vxorps	ymm4, ymm8, ymmword ptr [rsp + 0x160]
     6d2:      	vblendps	ymm0, ymm0, ymm3, 0xf   # ymm0 = ymm3[0,1,2,3],ymm0[4,5,6,7]
     6d8:      	vmulps	ymm3, ymm11, ymmword ptr [rip] # 0x6e0 <mag_general_rotate_Quatf_independent+0x6e0>
		00000000000006dc:  IMAGE_REL_AMD64_REL32	__ymm@0000000000000000000000000000000000000000000000000000000000000000
     6e0:      	vaddps	ymm0, ymm0, ymm5
     6e4:      	vdivps	ymm4, ymm4, ymm0
     6e8:      	vxorps	ymm5, ymm10, ymm8
     6ed:      	vdivps	ymm5, ymm5, ymm0
     6f1:      	vxorps	ymm7, ymm8, ymm7
     6f5:      	vdivps	ymm7, ymm7, ymm0
     6f9:      	vdivps	ymm8, ymm11, ymm0
     6fd:      	vsubps	ymm3, ymm3, ymm6
     701:      	vmulps	ymm0, ymm3, ymm7
     705:      	vmulps	ymm6, ymm8, ymm2
     709:      	vmovups	ymm10, ymmword ptr [rsp]
     70e:      	vmulps	ymm9, ymm10, ymm5
     712:      	vaddps	ymm0, ymm0, ymm6
     716:      	vmulps	ymm6, ymm1, ymm4
     71a:      	vsubps	ymm6, ymm9, ymm6
     71e:      	vmulps	ymm9, ymm3, ymm5
     722:      	vaddps	ymm0, ymm6, ymm0
     726:      	vmulps	ymm6, ymm8, ymm1
     72a:      	vaddps	ymm6, ymm9, ymm6
     72e:      	vmulps	ymm3, ymm3, ymm4
     732:      	vmulps	ymm8, ymm10, ymm8
     737:      	vaddps	ymm3, ymm8, ymm3
     73b:      	vmulps	ymm4, ymm2, ymm4
     73f:      	vmulps	ymm2, ymm2, ymm5
     743:      	vmulps	ymm1, ymm1, ymm7
     747:      	vsubps	ymm1, ymm1, ymm2
     74b:      	vmulps	ymm2, ymm10, ymm7
     74f:      	vsubps	ymm2, ymm4, ymm2
     753:      	vaddps	ymm1, ymm3, ymm1
     757:      	vaddps	ymm2, ymm6, ymm2
     75b:      	vpermpd	ymm3, ymm1, 0x60        # ymm3 = ymm1[0,0,2,1]
     761:      	vshufps	xmm4, xmm2, xmm2, 0xa1  # xmm4 = xmm2[1,0,2,2]
     766:      	vpermpd	ymm4, ymm4, 0x44        # ymm4 = ymm4[0,1,0,1]
     76c:      	vblendps	ymm3, ymm3, ymm4, 0x92  # ymm3 = ymm3[0],ymm4[1],ymm3[2,3],ymm4[4],ymm3[5,6],ymm4[7]
     772:      	vbroadcastsd	ymm4, xmm0
     777:      	vpermpd	ymm5, ymm1, 0xff        # ymm5 = ymm1[3,3,3,3]
     77d:      	vblendps	ymm3, ymm3, ymm4, 0x24  # ymm3 = ymm3[0,1],ymm4[2],ymm3[3,4],ymm4[5],ymm3[6,7]
     783:      	vshufps	ymm4, ymm2, ymm2, 0xf9  # ymm4 = ymm2[1,2,3,3,5,6,7,7]
     788:      	vpermpd	ymm4, ymm4, 0xea        # ymm4 = ymm4[2,2,2,3]
     78e:      	vblendps	ymm4, ymm4, ymm5, 0x24  # ymm4 = ymm4[0,1],ymm5[2],ymm4[3,4],ymm5[5],ymm4[6,7]
     794:      	vshufps	ymm2, ymm2, ymm2, 0xf0  # ymm2 = ymm2[0,0,3,3,4,4,7,7]
     799:      	vshufpd	ymm1, ymm1, ymm1, 0x1   # ymm1 = ymm1[1,0,2,2]
     79e:      	vblendps	ymm1, ymm1, ymm2, 0x24  # ymm1 = ymm1[0,1],ymm2[2],ymm1[3,4],ymm2[5],ymm1[6,7]
     7a4:      	vpermpd	ymm2, ymm0, 0xf6        # ymm2 = ymm0[2,1,3,3]
     7aa:      	vblendps	ymm2, ymm4, ymm2, 0x92  # ymm2 = ymm4[0],ymm2[1],ymm4[2,3],ymm2[4],ymm4[5,6],ymm2[7]
     7b0:      	vshufpd	ymm0, ymm0, ymm0, 0x3   # ymm0 = ymm0[1,1,2,2]
     7b5:      	vblendps	ymm0, ymm1, ymm0, 0x49  # ymm0 = ymm0[0],ymm1[1,2],ymm0[3],ymm1[4,5],ymm0[6],ymm1[7]
     7bb:      	vmovups	ymmword ptr [r10 + 0x20], ymm0
     7c1:      	vmovups	ymmword ptr [r10 + 0x40], ymm2
     7c7:      	vmovups	ymmword ptr [r10], ymm3
     7cc:      	add	r11, 0x100
     7d3:      	add	r10, 0x60
     7d7:      	add	r9, -0x8
     7db:      	jne	0x2c0 <mag_general_rotate_Quatf_independent+0x2c0>
     7e1:      	cmp	r8, rax
     7e4:      	je	0x238 <mag_general_rotate_Quatf_independent+0x238>
     7ea:      	jmp	0x96 <mag_general_rotate_Quatf_independent+0x96>

0000000000000000 <dex_rotateSSE2_Quatf8_independent>:
       0:      	sub	rsp, 0x68
       4:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovaps	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x10a <dex_rotateSSE2_Quatf8_independent+0x10a>
      30:      	add	rcx, 0xe0
      37:      	add	rdx, 0x40
      3b:      	nop	dword ptr [rax + rax]
      40:      	vmovaps	ymm0, ymmword ptr [rcx - 0x20]
      45:      	vmovaps	ymm1, ymmword ptr [rcx - 0x40]
      4a:      	vmovaps	ymm2, ymmword ptr [rcx - 0xe0]
      52:      	vmovaps	ymm3, ymmword ptr [rcx - 0xc0]
      5a:      	vmovaps	ymm4, ymmword ptr [rcx - 0xa0]
      62:      	vmovaps	ymm5, ymmword ptr [rcx - 0x60]
      67:      	vmulps	ymm6, ymm0, ymm3
      6b:      	vmulps	ymm7, ymm1, ymm4
      6f:      	vsubps	ymm6, ymm7, ymm6
      73:      	vmulps	ymm7, ymm5, ymm4
      77:      	vmulps	ymm8, ymm0, ymm2
      7b:      	vsubps	ymm7, ymm8, ymm7
      7f:      	vmulps	ymm8, ymm1, ymm2
      83:      	vmulps	ymm9, ymm5, ymm3
      87:      	vsubps	ymm8, ymm9, ymm8
      8c:      	vaddps	ymm6, ymm6, ymm6
      90:      	vaddps	ymm7, ymm7, ymm7
      94:      	vaddps	ymm8, ymm8, ymm8
      99:      	vmovaps	ymm9, ymmword ptr [rcx]
      9d:      	vmulps	ymm10, ymm9, ymm6
      a1:      	vmulps	ymm11, ymm9, ymm7
      a5:      	vmulps	ymm9, ymm9, ymm8
      aa:      	vaddps	ymm2, ymm10, ymm2
      ae:      	vaddps	ymm3, ymm11, ymm3
      b2:      	vaddps	ymm4, ymm9, ymm4
      b6:      	vmulps	ymm9, ymm0, ymm7
      ba:      	vmulps	ymm10, ymm8, ymm1
      be:      	vsubps	ymm9, ymm10, ymm9
      c3:      	vaddps	ymm2, ymm9, ymm2
      c7:      	vmulps	ymm8, ymm8, ymm5
      cb:      	vmulps	ymm0, ymm0, ymm6
      cf:      	vsubps	ymm0, ymm0, ymm8
      d4:      	vaddps	ymm0, ymm3, ymm0
      d8:      	vmulps	ymm1, ymm1, ymm6
      dc:      	vmulps	ymm3, ymm5, ymm7
      e0:      	vsubps	ymm1, ymm3, ymm1
      e4:      	vaddps	ymm1, ymm4, ymm1
      e8:      	vmovaps	ymmword ptr [rdx - 0x40], ymm2
      ed:      	vmovaps	ymmword ptr [rdx - 0x20], ymm0
      f2:      	vmovaps	ymmword ptr [rdx], ymm1
      f6:      	add	rcx, 0x100
      fd:      	add	rdx, 0x60
     101:      	dec	r8
     104:      	jne	0x40 <dex_rotateSSE2_Quatf8_independent+0x40>
     10a:      	vmovaps	xmm6, xmmword ptr [rsp]
     10f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     115:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     11b:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     121:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     127:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     12d:      	add	rsp, 0x68
     131:      	vzeroupper
     134:      	ret

0000000000000000 <mag_rotateSSE2_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbp
       b:      	push	rbx
       c:      	sub	rsp, 0x138
      13:      	vmovaps	xmmword ptr [rsp + 0x120], xmm14
      1c:      	vmovaps	xmmword ptr [rsp + 0x110], xmm13
      25:      	vmovaps	xmmword ptr [rsp + 0x100], xmm12
      2e:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm11
      37:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm10
      40:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm9
      49:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm8
      52:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm7
      5b:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm6
      64:      	test	r8, r8
      67:      	je	0x66d <mag_rotateSSE2_Quatf8_independent+0x66d>
      6d:      	cmp	r8, 0x8
      71:      	jb	0x9a <mag_rotateSSE2_Quatf8_independent+0x9a>
      73:      	mov	rax, r8
      76:      	shl	rax, 0x8
      7a:      	add	rax, rcx
      7d:      	cmp	rdx, rax
      80:      	jae	0x6d5 <mag_rotateSSE2_Quatf8_independent+0x6d5>
      86:      	lea	rax, [r8 + 2*r8]
      8a:      	shl	rax, 0x5
      8e:      	add	rax, rdx
      91:      	cmp	rcx, rax
      94:      	jae	0x6d5 <mag_rotateSSE2_Quatf8_independent+0x6d5>
      9a:      	mov	qword ptr [rsp + 0x48], 0x0
      a3:      	mov	r9, qword ptr [rsp + 0x48]
      a8:      	mov	rax, r9
      ab:      	shl	rax, 0x8
      af:      	add	rax, rcx
      b2:      	add	rax, 0xfc
      b8:      	lea	rcx, [r9 + 2*r9]
      bc:      	shl	rcx, 0x5
      c0:      	add	rcx, rdx
      c3:      	add	rcx, 0x5c
      c7:      	sub	r8, r9
      ca:      	nop	word ptr [rax + rax]
      d0:      	vmovss	xmm2, dword ptr [rax - 0xf4]
      d8:      	vmovsd	xmm3, qword ptr [rax - 0xfc]
      e0:      	vmovss	xmm0, dword ptr [rax - 0x7c]
      e5:      	vmovsd	xmm1, qword ptr [rax - 0x78]
      ea:      	vbroadcastss	xmm4, xmm3
      ef:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
      f5:      	vmulps	xmm5, xmm4, xmm1
      f9:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
      ff:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     103:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     109:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     10e:      	vmulps	xmm4, xmm4, xmm6
     112:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     116:      	vmulss	xmm7, xmm7, xmm0
     11a:      	vsubps	xmm4, xmm5, xmm4
     11e:      	vmulss	xmm5, xmm3, xmm1
     122:      	vsubss	xmm5, xmm7, xmm5
     126:      	vaddss	xmm5, xmm5, xmm5
     12a:      	vaddps	xmm4, xmm4, xmm4
     12e:      	vbroadcastss	xmm7, dword ptr [rax - 0x70]
     134:      	vmulps	xmm8, xmm7, xmm4
     138:      	vmulss	xmm7, xmm7, xmm5
     13c:      	vaddss	xmm2, xmm2, xmm7
     140:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     144:      	vmulps	xmm7, xmm1, xmm7
     148:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     14e:      	vaddps	xmm3, xmm8, xmm3
     152:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     157:      	vmulps	xmm5, xmm6, xmm5
     15b:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     15f:      	vsubps	xmm5, xmm7, xmm5
     163:      	vmulss	xmm0, xmm0, xmm6
     167:      	vmulss	xmm1, xmm1, xmm4
     16b:      	vsubss	xmm0, xmm0, xmm1
     16f:      	vaddps	xmm1, xmm3, xmm5
     173:      	vaddss	xmm0, xmm2, xmm0
     177:      	vmovlps	qword ptr [rcx - 0x5c], xmm1
     17c:      	vmovss	dword ptr [rcx - 0x54], xmm0
     181:      	vmovss	xmm2, dword ptr [rax - 0xe4]
     189:      	vmovss	xmm0, dword ptr [rax - 0x6c]
     18e:      	vmovsd	xmm3, qword ptr [rax - 0xec]
     196:      	vmovsd	xmm1, qword ptr [rax - 0x68]
     19b:      	vbroadcastss	xmm4, xmm3
     1a0:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     1a6:      	vmulps	xmm5, xmm4, xmm1
     1aa:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     1b0:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     1b5:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     1b9:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     1bf:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     1c3:      	vmulps	xmm4, xmm4, xmm6
     1c7:      	vmulss	xmm7, xmm7, xmm0
     1cb:      	vmulss	xmm8, xmm3, xmm1
     1cf:      	vsubss	xmm7, xmm7, xmm8
     1d4:      	vsubps	xmm4, xmm5, xmm4
     1d8:      	vaddps	xmm4, xmm4, xmm4
     1dc:      	vaddss	xmm5, xmm7, xmm7
     1e0:      	vbroadcastss	xmm7, dword ptr [rax - 0x60]
     1e6:      	vmulps	xmm8, xmm7, xmm4
     1ea:      	vmulss	xmm7, xmm7, xmm5
     1ee:      	vunpcklps	xmm9, xmm5, xmm4 # xmm9 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     1f2:      	vmulps	xmm9, xmm9, xmm1
     1f6:      	vaddss	xmm2, xmm2, xmm7
     1fa:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     200:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     205:      	vmulps	xmm5, xmm6, xmm5
     209:      	vaddps	xmm3, xmm8, xmm3
     20d:      	vsubps	xmm5, xmm9, xmm5
     211:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     215:      	vmulss	xmm0, xmm0, xmm6
     219:      	vaddps	xmm3, xmm3, xmm5
     21d:      	vmulss	xmm1, xmm1, xmm4
     221:      	vsubss	xmm0, xmm0, xmm1
     225:      	vaddss	xmm0, xmm2, xmm0
     229:      	vmovlps	qword ptr [rcx - 0x50], xmm3
     22e:      	vmovss	dword ptr [rcx - 0x48], xmm0
     233:      	vmovss	xmm2, dword ptr [rax - 0xd4]
     23b:      	vmovsd	xmm3, qword ptr [rax - 0xdc]
     243:      	vmovss	xmm0, dword ptr [rax - 0x5c]
     248:      	vmovsd	xmm1, qword ptr [rax - 0x58]
     24d:      	vbroadcastss	xmm4, xmm3
     252:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     258:      	vmulps	xmm5, xmm4, xmm1
     25c:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     262:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     266:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     26c:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     271:      	vmulps	xmm4, xmm4, xmm6
     275:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     279:      	vmulss	xmm7, xmm7, xmm0
     27d:      	vsubps	xmm4, xmm5, xmm4
     281:      	vmulss	xmm5, xmm3, xmm1
     285:      	vsubss	xmm5, xmm7, xmm5
     289:      	vaddss	xmm5, xmm5, xmm5
     28d:      	vaddps	xmm4, xmm4, xmm4
     291:      	vbroadcastss	xmm7, dword ptr [rax - 0x50]
     297:      	vmulps	xmm8, xmm7, xmm4
     29b:      	vmulss	xmm7, xmm7, xmm5
     29f:      	vaddss	xmm2, xmm2, xmm7
     2a3:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     2a7:      	vmulps	xmm7, xmm1, xmm7
     2ab:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     2b1:      	vaddps	xmm3, xmm8, xmm3
     2b5:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     2ba:      	vmulps	xmm5, xmm6, xmm5
     2be:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     2c2:      	vsubps	xmm5, xmm7, xmm5
     2c6:      	vmulss	xmm0, xmm0, xmm6
     2ca:      	vmulss	xmm1, xmm1, xmm4
     2ce:      	vsubss	xmm0, xmm0, xmm1
     2d2:      	vaddps	xmm1, xmm3, xmm5
     2d6:      	vaddss	xmm0, xmm2, xmm0
     2da:      	vmovlps	qword ptr [rcx - 0x44], xmm1
     2df:      	vmovss	dword ptr [rcx - 0x3c], xmm0
     2e4:      	vmovss	xmm2, dword ptr [rax - 0xc4]
     2ec:      	vmovss	xmm0, dword ptr [rax - 0x4c]
     2f1:      	vmovsd	xmm3, qword ptr [rax - 0xcc]
     2f9:      	vmovsd	xmm1, qword ptr [rax - 0x48]
     2fe:      	vbroadcastss	xmm4, xmm3
     303:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     309:      	vmulps	xmm5, xmm4, xmm1
     30d:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     313:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     318:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     31c:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     322:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     326:      	vmulps	xmm4, xmm4, xmm6
     32a:      	vmulss	xmm7, xmm7, xmm0
     32e:      	vmulss	xmm8, xmm3, xmm1
     332:      	vsubss	xmm7, xmm7, xmm8
     337:      	vsubps	xmm4, xmm5, xmm4
     33b:      	vaddps	xmm4, xmm4, xmm4
     33f:      	vaddss	xmm5, xmm7, xmm7
     343:      	vbroadcastss	xmm7, dword ptr [rax - 0x40]
     349:      	vmulps	xmm8, xmm7, xmm4
     34d:      	vmulss	xmm7, xmm7, xmm5
     351:      	vunpcklps	xmm9, xmm5, xmm4 # xmm9 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     355:      	vmulps	xmm9, xmm9, xmm1
     359:      	vaddss	xmm2, xmm2, xmm7
     35d:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     363:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     368:      	vmulps	xmm5, xmm6, xmm5
     36c:      	vaddps	xmm3, xmm8, xmm3
     370:      	vsubps	xmm5, xmm9, xmm5
     374:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     378:      	vmulss	xmm0, xmm0, xmm6
     37c:      	vaddps	xmm3, xmm3, xmm5
     380:      	vmulss	xmm1, xmm1, xmm4
     384:      	vsubss	xmm0, xmm0, xmm1
     388:      	vaddss	xmm0, xmm2, xmm0
     38c:      	vmovlps	qword ptr [rcx - 0x38], xmm3
     391:      	vmovss	dword ptr [rcx - 0x30], xmm0
     396:      	vmovss	xmm2, dword ptr [rax - 0xb4]
     39e:      	vmovsd	xmm3, qword ptr [rax - 0xbc]
     3a6:      	vmovss	xmm0, dword ptr [rax - 0x3c]
     3ab:      	vmovsd	xmm1, qword ptr [rax - 0x38]
     3b0:      	vbroadcastss	xmm4, xmm3
     3b5:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     3bb:      	vmulps	xmm5, xmm4, xmm1
     3bf:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     3c5:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     3c9:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     3cf:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     3d4:      	vmulps	xmm4, xmm4, xmm6
     3d8:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     3dc:      	vmulss	xmm7, xmm7, xmm0
     3e0:      	vsubps	xmm4, xmm5, xmm4
     3e4:      	vmulss	xmm5, xmm3, xmm1
     3e8:      	vsubss	xmm5, xmm7, xmm5
     3ec:      	vaddss	xmm5, xmm5, xmm5
     3f0:      	vaddps	xmm4, xmm4, xmm4
     3f4:      	vbroadcastss	xmm7, dword ptr [rax - 0x30]
     3fa:      	vmulps	xmm8, xmm7, xmm4
     3fe:      	vmulss	xmm7, xmm7, xmm5
     402:      	vaddss	xmm2, xmm2, xmm7
     406:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     40a:      	vmulps	xmm7, xmm1, xmm7
     40e:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     414:      	vaddps	xmm3, xmm8, xmm3
     418:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     41d:      	vmulps	xmm5, xmm6, xmm5
     421:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     425:      	vsubps	xmm5, xmm7, xmm5
     429:      	vmulss	xmm0, xmm0, xmm6
     42d:      	vmulss	xmm1, xmm1, xmm4
     431:      	vsubss	xmm0, xmm0, xmm1
     435:      	vaddps	xmm1, xmm3, xmm5
     439:      	vaddss	xmm0, xmm2, xmm0
     43d:      	vmovlps	qword ptr [rcx - 0x2c], xmm1
     442:      	vmovss	dword ptr [rcx - 0x24], xmm0
     447:      	vmovss	xmm2, dword ptr [rax - 0xa4]
     44f:      	vmovss	xmm0, dword ptr [rax - 0x2c]
     454:      	vmovsd	xmm3, qword ptr [rax - 0xac]
     45c:      	vmovsd	xmm1, qword ptr [rax - 0x28]
     461:      	vbroadcastss	xmm4, xmm3
     466:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     46c:      	vmulps	xmm5, xmm4, xmm1
     470:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     476:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     47b:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     47f:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     485:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     489:      	vmulps	xmm4, xmm4, xmm6
     48d:      	vmulss	xmm7, xmm7, xmm0
     491:      	vmulss	xmm8, xmm3, xmm1
     495:      	vsubss	xmm7, xmm7, xmm8
     49a:      	vsubps	xmm4, xmm5, xmm4
     49e:      	vaddps	xmm4, xmm4, xmm4
     4a2:      	vaddss	xmm5, xmm7, xmm7
     4a6:      	vbroadcastss	xmm7, dword ptr [rax - 0x20]
     4ac:      	vmulps	xmm8, xmm7, xmm4
     4b0:      	vmulss	xmm7, xmm7, xmm5
     4b4:      	vunpcklps	xmm9, xmm5, xmm4 # xmm9 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4b8:      	vmulps	xmm9, xmm9, xmm1
     4bc:      	vaddss	xmm2, xmm2, xmm7
     4c0:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     4c6:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     4cb:      	vmulps	xmm5, xmm6, xmm5
     4cf:      	vaddps	xmm3, xmm8, xmm3
     4d3:      	vsubps	xmm5, xmm9, xmm5
     4d7:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     4db:      	vmulss	xmm0, xmm0, xmm6
     4df:      	vaddps	xmm3, xmm3, xmm5
     4e3:      	vmulss	xmm1, xmm1, xmm4
     4e7:      	vsubss	xmm0, xmm0, xmm1
     4eb:      	vaddss	xmm0, xmm2, xmm0
     4ef:      	vmovlps	qword ptr [rcx - 0x20], xmm3
     4f4:      	vmovss	dword ptr [rcx - 0x18], xmm0
     4f9:      	vmovss	xmm2, dword ptr [rax - 0x94]
     501:      	vmovsd	xmm3, qword ptr [rax - 0x9c]
     509:      	vmovss	xmm0, dword ptr [rax - 0x1c]
     50e:      	vmovsd	xmm1, qword ptr [rax - 0x18]
     513:      	vbroadcastss	xmm4, xmm3
     518:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     51e:      	vmulps	xmm5, xmm4, xmm1
     522:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     528:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     52c:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     532:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     537:      	vmulps	xmm4, xmm4, xmm6
     53b:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     53f:      	vmulss	xmm7, xmm7, xmm0
     543:      	vsubps	xmm4, xmm5, xmm4
     547:      	vmulss	xmm5, xmm3, xmm1
     54b:      	vsubss	xmm5, xmm7, xmm5
     54f:      	vaddss	xmm5, xmm5, xmm5
     553:      	vaddps	xmm4, xmm4, xmm4
     557:      	vbroadcastss	xmm7, dword ptr [rax - 0x10]
     55d:      	vmulps	xmm8, xmm7, xmm4
     561:      	vmulss	xmm7, xmm7, xmm5
     565:      	vaddss	xmm2, xmm2, xmm7
     569:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     56d:      	vmulps	xmm7, xmm1, xmm7
     571:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     577:      	vaddps	xmm3, xmm8, xmm3
     57b:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     580:      	vmulps	xmm5, xmm6, xmm5
     584:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     588:      	vsubps	xmm5, xmm7, xmm5
     58c:      	vmulss	xmm0, xmm0, xmm6
     590:      	vmulss	xmm1, xmm1, xmm4
     594:      	vsubss	xmm0, xmm0, xmm1
     598:      	vaddps	xmm1, xmm3, xmm5
     59c:      	vaddss	xmm0, xmm2, xmm0
     5a0:      	vmovlps	qword ptr [rcx - 0x14], xmm1
     5a5:      	vmovss	dword ptr [rcx - 0xc], xmm0
     5aa:      	vmovss	xmm2, dword ptr [rax - 0x84]
     5b2:      	vmovss	xmm0, dword ptr [rax - 0xc]
     5b7:      	vmovsd	xmm3, qword ptr [rax - 0x8c]
     5bf:      	vmovsd	xmm1, qword ptr [rax - 0x8]
     5c4:      	vbroadcastss	xmm4, xmm3
     5c9:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     5cf:      	vmulps	xmm5, xmm4, xmm1
     5d3:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     5d9:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     5de:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     5e2:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     5e8:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     5ec:      	vmulps	xmm4, xmm4, xmm6
     5f0:      	vmulss	xmm7, xmm7, xmm0
     5f4:      	vmulss	xmm8, xmm3, xmm1
     5f8:      	vsubss	xmm7, xmm7, xmm8
     5fd:      	vsubps	xmm4, xmm5, xmm4
     601:      	vaddps	xmm4, xmm4, xmm4
     605:      	vaddss	xmm5, xmm7, xmm7
     609:      	vbroadcastss	xmm7, dword ptr [rax]
     60e:      	vmulps	xmm8, xmm7, xmm4
     612:      	vmulss	xmm7, xmm7, xmm5
     616:      	vunpcklps	xmm9, xmm5, xmm4 # xmm9 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     61a:      	vmulps	xmm9, xmm9, xmm1
     61e:      	vaddss	xmm2, xmm2, xmm7
     622:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     628:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     62d:      	vmulps	xmm5, xmm6, xmm5
     631:      	vaddps	xmm3, xmm8, xmm3
     635:      	vsubps	xmm5, xmm9, xmm5
     639:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     63d:      	vmulss	xmm0, xmm0, xmm6
     641:      	vaddps	xmm3, xmm3, xmm5
     645:      	vmulss	xmm1, xmm1, xmm4
     649:      	vsubss	xmm0, xmm0, xmm1
     64d:      	vaddss	xmm0, xmm2, xmm0
     651:      	vmovlps	qword ptr [rcx - 0x8], xmm3
     656:      	vmovss	dword ptr [rcx], xmm0
     65a:      	add	rax, 0x100
     660:      	add	rcx, 0x60
     664:      	dec	r8
     667:      	jne	0xd0 <mag_rotateSSE2_Quatf8_independent+0xd0>
     66d:      	vmovaps	xmm6, xmmword ptr [rsp + 0xa0]
     676:      	vmovaps	xmm7, xmmword ptr [rsp + 0xb0]
     67f:      	vmovaps	xmm8, xmmword ptr [rsp + 0xc0]
     688:      	vmovaps	xmm9, xmmword ptr [rsp + 0xd0]
     691:      	vmovaps	xmm10, xmmword ptr [rsp + 0xe0]
     69a:      	vmovaps	xmm11, xmmword ptr [rsp + 0xf0]
     6a3:      	vmovaps	xmm12, xmmword ptr [rsp + 0x100]
     6ac:      	vmovaps	xmm13, xmmword ptr [rsp + 0x110]
     6b5:      	vmovaps	xmm14, xmmword ptr [rsp + 0x120]
     6be:      	add	rsp, 0x138
     6c5:      	pop	rbx
     6c6:      	pop	rbp
     6c7:      	pop	rdi
     6c8:      	pop	rsi
     6c9:      	pop	r12
     6cb:      	pop	r13
     6cd:      	pop	r14
     6cf:      	pop	r15
     6d1:      	vzeroupper
     6d4:      	ret
     6d5:      	mov	qword ptr [rsp + 0x88], r8
     6dd:      	and	r8, -0x8
     6e1:      	mov	qword ptr [rsp + 0x48], r8
     6e6:      	xor	r13d, r13d
     6e9:      	nop	dword ptr [rax]
     6f0:      	mov	qword ptr [rsp + 0x18], r13
     6f5:      	mov	rbx, r13
     6f8:      	or	rbx, 0x1
     6fc:      	mov	rsi, qword ptr [rsp + 0x18]
     701:      	or	r13, 0x2
     705:      	or	rsi, 0x3
     709:      	mov	rbp, qword ptr [rsp + 0x18]
     70e:      	mov	rax, qword ptr [rsp + 0x18]
     713:      	or	rbp, 0x4
     717:      	or	rax, 0x5
     71b:      	mov	r8, qword ptr [rsp + 0x18]
     720:      	mov	r12, qword ptr [rsp + 0x18]
     725:      	or	r8, 0x6
     729:      	or	r12, 0x7
     72d:      	mov	r11, qword ptr [rsp + 0x18]
     732:      	shl	r11, 0x8
     736:      	lea	r10, [rsi + 2*rsi]
     73a:      	lea	r9, [2*rbp]
     742:      	add	r9, rbp
     745:      	shl	rsi, 0x8
     749:      	shl	rbp, 0x8
     74d:      	lea	rdi, [rax + 2*rax]
     751:      	mov	r15, rax
     754:      	shl	r15, 0x8
     758:      	lea	rax, [r8 + 2*r8]
     75c:      	mov	qword ptr [rsp + 0x8], rax
     761:      	lea	rax, [r12 + 2*r12]
     765:      	mov	qword ptr [rsp + 0x10], rax
     76a:      	shl	r8, 0x8
     76e:      	mov	r14, qword ptr [rsp + 0x18]
     773:      	lea	rax, [r14 + 2*r14]
     777:      	shl	rax, 0x5
     77b:      	shl	r12, 0x8
     77f:      	lea	r14, [rbx + 2*rbx]
     783:      	shl	rbx, 0x8
     787:      	shl	r14, 0x5
     78b:      	mov	qword ptr [rsp + 0x50], r14
     790:      	lea	r14, [2*r13]
     798:      	add	r14, r13
     79b:      	shl	r13, 0x8
     79f:      	shl	r14, 0x5
     7a3:      	shl	r10, 0x5
     7a7:      	mov	qword ptr [rsp + 0x98], r10
     7af:      	shl	r9, 0x5
     7b3:      	mov	qword ptr [rsp + 0x20], r9
     7b8:      	vmovss	xmm0, dword ptr [rcx + rbp]
     7bd:      	vmovss	xmm1, dword ptr [rcx + rbp + 0x4]
     7c3:      	vmovss	xmm2, dword ptr [rcx + r11]
     7c9:      	vmovss	xmm3, dword ptr [rcx + rbp + 0x8]
     7cf:      	vmovss	xmm4, dword ptr [rcx + r11 + 0x4]
     7d6:      	vmovss	xmm5, dword ptr [rcx + r11 + 0x8]
     7dd:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r15], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     7e4:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbx], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     7eb:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     7f2:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rbx + 0x4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     7fa:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r15 + 0x4], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     802:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x4], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     80a:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x8], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     812:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbx + 0x8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     81a:      	vinsertps	xmm6, xmm0, dword ptr [rcx + r8], 0x20 # xmm6 = xmm0[0,1],mem[0],xmm0[3]
     821:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     829:      	vinsertps	xmm0, xmm2, dword ptr [rcx + rsi], 0x30 # xmm0 = xmm2[0,1,2],mem[0]
     830:      	shl	rdi, 0x5
     834:      	mov	qword ptr [rsp + 0x58], rdi
     839:      	vmovss	xmm2, dword ptr [rcx + rbp + 0x84]
     842:      	vinsertps	xmm7, xmm1, dword ptr [rcx + r8 + 0x4], 0x20 # xmm7 = xmm1[0,1],mem[0],xmm1[3]
     84a:      	vinsertps	xmm8, xmm2, dword ptr [rcx + r15 + 0x84], 0x10 # xmm8 = xmm2[0],mem[0],xmm2[2,3]
     855:      	vinsertps	xmm1, xmm4, dword ptr [rcx + rsi + 0x4], 0x30 # xmm1 = xmm4[0,1,2],mem[0]
     85d:      	mov	rdi, qword ptr [rsp + 0x8]
     862:      	shl	rdi, 0x5
     866:      	vmovss	xmm2, dword ptr [rcx + r11 + 0x84]
     870:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r8 + 0x8], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     878:      	vinsertps	xmm4, xmm2, dword ptr [rcx + rbx + 0x84], 0x10 # xmm4 = xmm2[0],mem[0],xmm2[2,3]
     883:      	vinsertps	xmm2, xmm5, dword ptr [rcx + rsi + 0x8], 0x30 # xmm2 = xmm5[0,1,2],mem[0]
     88b:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x84], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     896:      	vinsertps	xmm5, xmm8, dword ptr [rcx + r8 + 0x84], 0x20 # xmm5 = xmm8[0,1],mem[0],xmm8[3]
     8a1:      	mov	r9, qword ptr [rsp + 0x10]
     8a6:      	shl	r9, 0x5
     8aa:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x88]
     8b3:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rsi + 0x84], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     8be:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x88], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     8c9:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r8 + 0x88], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     8d4:      	vmovss	xmm9, dword ptr [rcx + rbp + 0x80]
     8dd:      	vmovss	xmm10, dword ptr [rcx + r11 + 0x88]
     8e7:      	mov	r10, r12
     8ea:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r12], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     8f1:      	vinsertps	xmm10, xmm10, dword ptr [rcx + rbx + 0x88], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
     8fc:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r12 + 0x4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     904:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r13 + 0x88], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
     90f:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0x8], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     917:      	vinsertps	xmm10, xmm10, dword ptr [rcx + rsi + 0x88], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     922:      	mov	r12, rsi
     925:      	vinsertps	xmm11, xmm5, dword ptr [rcx + r10 + 0x84], 0x30 # xmm11 = xmm5[0,1,2],mem[0]
     930:      	mov	rsi, r10
     933:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r15 + 0x80], 0x10 # xmm5 = xmm9[0],mem[0],xmm9[2,3]
     93e:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x88], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     949:      	vmovss	xmm9, dword ptr [rcx + r11 + 0x80]
     953:      	mov	qword ptr [rsp + 0x30], r11
     958:      	mov	qword ptr [rsp + 0x70], r8
     95d:      	vinsertps	xmm12, xmm5, dword ptr [rcx + r8 + 0x80], 0x20 # xmm12 = xmm5[0,1],mem[0],xmm5[3]
     968:      	vinsertf128	ymm5, ymm0, xmm6, 0x1
     96e:      	vinsertf128	ymm6, ymm1, xmm7, 0x1
     974:      	vinsertps	xmm1, xmm12, dword ptr [rcx + r10 + 0x80], 0x30 # xmm1 = xmm12[0,1,2],mem[0]
     97f:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     985:      	vinsertf128	ymm0, ymm4, xmm11, 0x1
     98b:      	mov	qword ptr [rsp + 0x68], rbx
     990:      	vinsertps	xmm3, xmm9, dword ptr [rcx + rbx + 0x80], 0x10 # xmm3 = xmm9[0],mem[0],xmm9[2,3]
     99b:      	vmulps	ymm7, ymm2, ymm0
     99f:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
     9a5:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x80], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     9b0:      	vmulps	ymm8, ymm6, ymm4
     9b4:      	mov	qword ptr [rsp + 0x28], r12
     9b9:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0x80], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     9c4:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
     9ca:      	vmulps	ymm3, ymm5, ymm4
     9ce:      	vmovss	xmm9, dword ptr [rcx + rbp + 0x8c]
     9d7:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r15 + 0x8c], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
     9e2:      	vmulps	ymm10, ymm2, ymm1
     9e6:      	vmulps	ymm11, ymm6, ymm1
     9ea:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r8 + 0x8c], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
     9f5:      	vsubps	ymm7, ymm7, ymm8
     9fa:      	vmulps	ymm8, ymm5, ymm0
     9fe:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r10 + 0x8c], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     a09:      	vsubps	ymm10, ymm3, ymm10
     a0e:      	vmovss	xmm3, dword ptr [rcx + r11 + 0x8c]
     a18:      	vinsertps	xmm12, xmm3, dword ptr [rcx + rbx + 0x8c], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
     a23:      	vsubps	ymm8, ymm11, ymm8
     a28:      	vaddps	ymm3, ymm7, ymm7
     a2c:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r13 + 0x8c], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
     a37:      	vaddps	ymm7, ymm10, ymm10
     a3c:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r12 + 0x8c], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
     a47:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
     a4d:      	vaddps	ymm8, ymm8, ymm8
     a52:      	vmulps	ymm10, ymm9, ymm3
     a56:      	vmulps	ymm11, ymm9, ymm7
     a5a:      	vmulps	ymm9, ymm9, ymm8
     a5f:      	vaddps	ymm5, ymm10, ymm5
     a63:      	vaddps	ymm6, ymm11, ymm6
     a67:      	vmulps	ymm10, ymm8, ymm0
     a6b:      	vmulps	ymm11, ymm4, ymm7
     a6f:      	vaddps	ymm2, ymm9, ymm2
     a73:      	vsubps	ymm9, ymm10, ymm11
     a78:      	vmulps	ymm4, ymm4, ymm3
     a7c:      	vmulps	ymm8, ymm8, ymm1
     a80:      	vaddps	ymm5, ymm9, ymm5
     a84:      	vmovss	dword ptr [rdx + rax], xmm5
     a89:      	mov	r10, qword ptr [rsp + 0x50]
     a8e:      	vextractps	dword ptr [rdx + r10], xmm5, 0x1
     a95:      	vsubps	ymm4, ymm4, ymm8
     a9a:      	vextractps	dword ptr [rdx + r14], xmm5, 0x2
     aa1:      	mov	rbx, qword ptr [rsp + 0x98]
     aa9:      	vextractps	dword ptr [rdx + rbx], xmm5, 0x3
     ab0:      	vextractf128	xmm5, ymm5, 0x1
     ab6:      	mov	r8, qword ptr [rsp + 0x20]
     abb:      	vmovss	dword ptr [rdx + r8], xmm5
     ac1:      	mov	r11, qword ptr [rsp + 0x58]
     ac6:      	vextractps	dword ptr [rdx + r11], xmm5, 0x1
     acd:      	vaddps	ymm4, ymm6, ymm4
     ad1:      	mov	r12, rdi
     ad4:      	vextractps	dword ptr [rdx + rdi], xmm5, 0x2
     adb:      	vmulps	ymm1, ymm1, ymm7
     adf:      	vextractps	dword ptr [rdx + r9], xmm5, 0x3
     ae6:      	vmovss	dword ptr [rdx + rax + 0x4], xmm4
     aec:      	mov	rdi, rax
     aef:      	mov	qword ptr [rsp + 0x38], rax
     af4:      	vextractps	dword ptr [rdx + r10 + 0x4], xmm4, 0x1
     afc:      	vmulps	ymm0, ymm0, ymm3
     b00:      	vextractps	dword ptr [rdx + r14 + 0x4], xmm4, 0x2
     b08:      	vextractf128	xmm3, ymm4, 0x1
     b0e:      	vextractps	dword ptr [rdx + rbx + 0x4], xmm4, 0x3
     b16:      	mov	rax, r8
     b19:      	vmovss	dword ptr [rdx + r8 + 0x4], xmm3
     b20:      	vextractps	dword ptr [rdx + r11 + 0x4], xmm3, 0x1
     b28:      	vsubps	ymm0, ymm1, ymm0
     b2c:      	mov	qword ptr [rsp + 0x8], r12
     b31:      	vextractps	dword ptr [rdx + r12 + 0x4], xmm3, 0x2
     b39:      	vaddps	ymm0, ymm2, ymm0
     b3d:      	vextractps	dword ptr [rdx + r9 + 0x4], xmm3, 0x3
     b45:      	mov	qword ptr [rsp + 0x10], r9
     b4a:      	vmovss	dword ptr [rdx + rdi + 0x8], xmm0
     b50:      	vextractps	dword ptr [rdx + r10 + 0x8], xmm0, 0x1
     b58:      	vextractps	dword ptr [rdx + r14 + 0x8], xmm0, 0x2
     b60:      	vextractf128	xmm1, ymm0, 0x1
     b66:      	vextractps	dword ptr [rdx + rbx + 0x8], xmm0, 0x3
     b6e:      	mov	r8, rbx
     b71:      	vmovss	dword ptr [rdx + rax + 0x8], xmm1
     b77:      	vextractps	dword ptr [rdx + r11 + 0x8], xmm1, 0x1
     b7f:      	vextractps	dword ptr [rdx + r12 + 0x8], xmm1, 0x2
     b87:      	vextractps	dword ptr [rdx + r9 + 0x8], xmm1, 0x3
     b8f:      	vmovss	xmm0, dword ptr [rcx + rbp + 0x10]
     b95:      	vmovss	xmm1, dword ptr [rcx + rbp + 0x14]
     b9b:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r15 + 0x10], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     ba3:      	vmovss	xmm2, dword ptr [rcx + rbp + 0x18]
     ba9:      	mov	r10, qword ptr [rsp + 0x30]
     bae:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x10]
     bb5:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x14]
     bbc:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x18]
     bc3:      	mov	rdi, qword ptr [rsp + 0x68]
     bc8:      	vinsertps	xmm3, xmm3, dword ptr [rcx + rdi + 0x10], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     bd0:      	mov	r11, qword ptr [rsp + 0x70]
     bd5:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r11 + 0x10], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     bdd:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r15 + 0x14], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     be5:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x10], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     bed:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rdi + 0x14], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     bf5:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0x14], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     bfd:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0x18], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     c05:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x14], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     c0d:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rdi + 0x18], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     c15:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r11 + 0x18], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     c1d:      	vmovss	xmm6, dword ptr [rcx + rbp + 0x94]
     c26:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x18], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     c2e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r15 + 0x94], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
     c39:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0x94], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     c44:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x94]
     c4e:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x10], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     c56:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rdi + 0x94], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     c61:      	mov	r9, qword ptr [rsp + 0x28]
     c66:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     c6e:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r13 + 0x94], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     c79:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x14], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     c81:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x98]
     c8a:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x14], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     c92:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x98], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     c9d:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x18], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     ca5:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r11 + 0x98], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     cb0:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x18], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
     cb8:      	vmovss	xmm5, dword ptr [rcx + rbp + 0x90]
     cc1:      	vmovss	xmm10, dword ptr [rcx + r10 + 0x98]
     ccb:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0x94], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
     cd6:      	vinsertps	xmm6, xmm10, dword ptr [rcx + rdi + 0x98], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
     ce1:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0x94], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     cec:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0x98], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     cf7:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0x98], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     d02:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x90], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     d0d:      	mov	qword ptr [rsp + 0x90], r15
     d15:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0x98], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
     d20:      	vmovss	xmm12, dword ptr [rcx + r10 + 0x90]
     d2a:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r11 + 0x90], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
     d35:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
     d3b:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
     d41:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0x90], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
     d4c:      	mov	qword ptr [rsp + 0x40], rsi
     d51:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
     d57:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
     d5d:      	vinsertps	xmm3, xmm12, dword ptr [rcx + rdi + 0x90], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
     d68:      	vmulps	ymm7, ymm2, ymm0
     d6c:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
     d72:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x90], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     d7d:      	vmulps	ymm8, ymm6, ymm4
     d81:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x90], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     d8c:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
     d92:      	vmulps	ymm3, ymm5, ymm4
     d96:      	vmovss	xmm9, dword ptr [rcx + rbp + 0x9c]
     d9f:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r15 + 0x9c], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
     daa:      	vmulps	ymm10, ymm2, ymm1
     dae:      	vmulps	ymm11, ymm6, ymm1
     db2:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0x9c], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
     dbd:      	vsubps	ymm7, ymm7, ymm8
     dc2:      	vmulps	ymm8, ymm5, ymm0
     dc6:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0x9c], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     dd1:      	vsubps	ymm10, ymm3, ymm10
     dd6:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x9c]
     de0:      	vinsertps	xmm12, xmm3, dword ptr [rcx + rdi + 0x9c], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
     deb:      	vsubps	ymm8, ymm11, ymm8
     df0:      	vaddps	ymm3, ymm7, ymm7
     df4:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r13 + 0x9c], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
     dff:      	vaddps	ymm7, ymm10, ymm10
     e04:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0x9c], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
     e0f:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
     e15:      	vaddps	ymm8, ymm8, ymm8
     e1a:      	vmulps	ymm10, ymm9, ymm3
     e1e:      	vmulps	ymm11, ymm9, ymm7
     e22:      	vmulps	ymm9, ymm9, ymm8
     e27:      	vaddps	ymm5, ymm10, ymm5
     e2b:      	vaddps	ymm6, ymm11, ymm6
     e2f:      	vmulps	ymm10, ymm8, ymm0
     e33:      	vmulps	ymm11, ymm4, ymm7
     e37:      	vaddps	ymm2, ymm9, ymm2
     e3b:      	vsubps	ymm9, ymm10, ymm11
     e40:      	vmulps	ymm4, ymm4, ymm3
     e44:      	vmulps	ymm8, ymm8, ymm1
     e48:      	vaddps	ymm5, ymm9, ymm5
     e4c:      	mov	r9, qword ptr [rsp + 0x38]
     e51:      	vmovss	dword ptr [rdx + r9 + 0xc], xmm5
     e58:      	mov	r12, qword ptr [rsp + 0x50]
     e5d:      	vextractps	dword ptr [rdx + r12 + 0xc], xmm5, 0x1
     e65:      	vsubps	ymm4, ymm4, ymm8
     e6a:      	mov	rdi, r14
     e6d:      	vextractps	dword ptr [rdx + r14 + 0xc], xmm5, 0x2
     e75:      	vextractps	dword ptr [rdx + rbx + 0xc], xmm5, 0x3
     e7d:      	vextractf128	xmm5, ymm5, 0x1
     e83:      	mov	rax, qword ptr [rsp + 0x20]
     e88:      	vmovss	dword ptr [rdx + rax + 0xc], xmm5
     e8e:      	mov	r14, qword ptr [rsp + 0x58]
     e93:      	vextractps	dword ptr [rdx + r14 + 0xc], xmm5, 0x1
     e9b:      	vaddps	ymm4, ymm6, ymm4
     e9f:      	mov	r15, qword ptr [rsp + 0x8]
     ea4:      	vextractps	dword ptr [rdx + r15 + 0xc], xmm5, 0x2
     eac:      	vmulps	ymm1, ymm1, ymm7
     eb0:      	mov	rbx, qword ptr [rsp + 0x10]
     eb5:      	vextractps	dword ptr [rdx + rbx + 0xc], xmm5, 0x3
     ebd:      	vmovss	dword ptr [rdx + r9 + 0x10], xmm4
     ec4:      	vextractps	dword ptr [rdx + r12 + 0x10], xmm4, 0x1
     ecc:      	vmulps	ymm0, ymm0, ymm3
     ed0:      	vextractps	dword ptr [rdx + rdi + 0x10], xmm4, 0x2
     ed8:      	vextractf128	xmm3, ymm4, 0x1
     ede:      	vextractps	dword ptr [rdx + r8 + 0x10], xmm4, 0x3
     ee6:      	vmovss	dword ptr [rdx + rax + 0x10], xmm3
     eec:      	vextractps	dword ptr [rdx + r14 + 0x10], xmm3, 0x1
     ef4:      	vsubps	ymm0, ymm1, ymm0
     ef8:      	vextractps	dword ptr [rdx + r15 + 0x10], xmm3, 0x2
     f00:      	vaddps	ymm0, ymm2, ymm0
     f04:      	mov	r11, rbx
     f07:      	vextractps	dword ptr [rdx + rbx + 0x10], xmm3, 0x3
     f0f:      	vmovss	dword ptr [rdx + r9 + 0x14], xmm0
     f16:      	mov	rbx, r9
     f19:      	vextractps	dword ptr [rdx + r12 + 0x14], xmm0, 0x1
     f21:      	vextractps	dword ptr [rdx + rdi + 0x14], xmm0, 0x2
     f29:      	vextractf128	xmm1, ymm0, 0x1
     f2f:      	vextractps	dword ptr [rdx + r8 + 0x14], xmm0, 0x3
     f37:      	vmovss	dword ptr [rdx + rax + 0x14], xmm1
     f3d:      	vextractps	dword ptr [rdx + r14 + 0x14], xmm1, 0x1
     f45:      	vextractps	dword ptr [rdx + r15 + 0x14], xmm1, 0x2
     f4d:      	vextractps	dword ptr [rdx + r11 + 0x14], xmm1, 0x3
     f55:      	mov	r15, rbp
     f58:      	vmovss	xmm0, dword ptr [rcx + rbp + 0x20]
     f5e:      	vmovss	xmm1, dword ptr [rcx + rbp + 0x24]
     f64:      	mov	rbp, qword ptr [rsp + 0x90]
     f6c:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x20], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     f74:      	vmovss	xmm2, dword ptr [rcx + r15 + 0x28]
     f7b:      	mov	rax, r15
     f7e:      	mov	r10, qword ptr [rsp + 0x30]
     f83:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x20]
     f8a:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x24]
     f91:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x28]
     f98:      	mov	r15, qword ptr [rsp + 0x68]
     f9d:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x20], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     fa5:      	mov	r11, qword ptr [rsp + 0x70]
     faa:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r11 + 0x20], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     fb2:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x24], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     fba:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x20], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     fc2:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x24], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     fca:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0x24], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     fd2:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x28], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     fda:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x24], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     fe2:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x28], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     fea:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r11 + 0x28], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     ff2:      	vmovss	xmm6, dword ptr [rcx + rax + 0xa4]
     ffb:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x28], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1003:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xa4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    100e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0xa4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1019:      	vmovss	xmm7, dword ptr [rcx + r10 + 0xa4]
    1023:      	mov	rsi, qword ptr [rsp + 0x40]
    1028:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x20], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    1030:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xa4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    103b:      	mov	r9, qword ptr [rsp + 0x28]
    1040:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x20], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1048:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r13 + 0xa4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1053:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x24], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    105b:      	vmovss	xmm8, dword ptr [rcx + rax + 0xa8]
    1064:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x24], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    106c:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xa8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1077:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x28], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    107f:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r11 + 0xa8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    108a:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x28], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    1092:      	vmovss	xmm5, dword ptr [rcx + rax + 0xa0]
    109b:      	mov	qword ptr [rsp + 0x60], rax
    10a0:      	vmovss	xmm10, dword ptr [rcx + r10 + 0xa8]
    10aa:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xa4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    10b5:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xa8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    10c0:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0xa4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    10cb:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xa8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    10d6:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xa8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    10e1:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xa0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    10ec:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0xa8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    10f7:      	vmovss	xmm12, dword ptr [rcx + r10 + 0xa0]
    1101:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r11 + 0xa0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    110c:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    1112:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    1118:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xa0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    1123:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    1129:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    112f:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xa0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    113a:      	vmulps	ymm7, ymm2, ymm0
    113e:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    1144:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0xa0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    114f:      	vmulps	ymm8, ymm6, ymm4
    1153:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0xa0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    115e:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    1164:      	vmulps	ymm3, ymm5, ymm4
    1168:      	vmovss	xmm9, dword ptr [rcx + rax + 0xac]
    1171:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xac], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    117c:      	vmulps	ymm10, ymm2, ymm1
    1180:      	vmulps	ymm11, ymm6, ymm1
    1184:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0xac], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    118f:      	vsubps	ymm7, ymm7, ymm8
    1194:      	vmulps	ymm8, ymm5, ymm0
    1198:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xac], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    11a3:      	vsubps	ymm10, ymm3, ymm10
    11a8:      	vmovss	xmm3, dword ptr [rcx + r10 + 0xac]
    11b2:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xac], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    11bd:      	vsubps	ymm8, ymm11, ymm8
    11c2:      	vaddps	ymm3, ymm7, ymm7
    11c6:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r13 + 0xac], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    11d1:      	vaddps	ymm7, ymm10, ymm10
    11d6:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0xac], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    11e1:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    11e7:      	vaddps	ymm8, ymm8, ymm8
    11ec:      	vmulps	ymm10, ymm9, ymm3
    11f0:      	vmulps	ymm11, ymm9, ymm7
    11f4:      	vmulps	ymm9, ymm9, ymm8
    11f9:      	vaddps	ymm5, ymm10, ymm5
    11fd:      	vaddps	ymm6, ymm11, ymm6
    1201:      	vmulps	ymm10, ymm8, ymm0
    1205:      	vmulps	ymm11, ymm4, ymm7
    1209:      	vaddps	ymm2, ymm9, ymm2
    120d:      	vsubps	ymm9, ymm10, ymm11
    1212:      	vmulps	ymm4, ymm4, ymm3
    1216:      	vmulps	ymm8, ymm8, ymm1
    121a:      	vaddps	ymm5, ymm9, ymm5
    121e:      	vmovss	dword ptr [rdx + rbx + 0x18], xmm5
    1224:      	vextractps	dword ptr [rdx + r12 + 0x18], xmm5, 0x1
    122c:      	vsubps	ymm4, ymm4, ymm8
    1231:      	mov	r9, rdi
    1234:      	vextractps	dword ptr [rdx + rdi + 0x18], xmm5, 0x2
    123c:      	vextractps	dword ptr [rdx + r8 + 0x18], xmm5, 0x3
    1244:      	vextractf128	xmm5, ymm5, 0x1
    124a:      	mov	r11, qword ptr [rsp + 0x20]
    124f:      	vmovss	dword ptr [rdx + r11 + 0x18], xmm5
    1256:      	mov	rsi, r14
    1259:      	vextractps	dword ptr [rdx + r14 + 0x18], xmm5, 0x1
    1261:      	vaddps	ymm4, ymm6, ymm4
    1265:      	mov	r14, qword ptr [rsp + 0x8]
    126a:      	vextractps	dword ptr [rdx + r14 + 0x18], xmm5, 0x2
    1272:      	vmulps	ymm1, ymm1, ymm7
    1276:      	mov	r15, qword ptr [rsp + 0x10]
    127b:      	vextractps	dword ptr [rdx + r15 + 0x18], xmm5, 0x3
    1283:      	vmovss	dword ptr [rdx + rbx + 0x1c], xmm4
    1289:      	vextractps	dword ptr [rdx + r12 + 0x1c], xmm4, 0x1
    1291:      	mov	rdi, r12
    1294:      	vmulps	ymm0, ymm0, ymm3
    1298:      	vextractps	dword ptr [rdx + r9 + 0x1c], xmm4, 0x2
    12a0:      	mov	qword ptr [rsp + 0x80], r9
    12a8:      	vextractf128	xmm3, ymm4, 0x1
    12ae:      	vextractps	dword ptr [rdx + r8 + 0x1c], xmm4, 0x3
    12b6:      	vmovss	dword ptr [rdx + r11 + 0x1c], xmm3
    12bd:      	vextractps	dword ptr [rdx + rsi + 0x1c], xmm3, 0x1
    12c5:      	vsubps	ymm0, ymm1, ymm0
    12c9:      	vextractps	dword ptr [rdx + r14 + 0x1c], xmm3, 0x2
    12d1:      	vaddps	ymm0, ymm2, ymm0
    12d5:      	vextractps	dword ptr [rdx + r15 + 0x1c], xmm3, 0x3
    12dd:      	vmovss	dword ptr [rdx + rbx + 0x20], xmm0
    12e3:      	vextractps	dword ptr [rdx + rdi + 0x20], xmm0, 0x1
    12eb:      	vextractps	dword ptr [rdx + r9 + 0x20], xmm0, 0x2
    12f3:      	vextractf128	xmm1, ymm0, 0x1
    12f9:      	vextractps	dword ptr [rdx + r8 + 0x20], xmm0, 0x3
    1301:      	vmovss	dword ptr [rdx + r11 + 0x20], xmm1
    1308:      	vextractps	dword ptr [rdx + rsi + 0x20], xmm1, 0x1
    1310:      	mov	rbx, rsi
    1313:      	vextractps	dword ptr [rdx + r14 + 0x20], xmm1, 0x2
    131b:      	vextractps	dword ptr [rdx + r15 + 0x20], xmm1, 0x3
    1323:      	mov	r14, qword ptr [rsp + 0x60]
    1328:      	vmovss	xmm0, dword ptr [rcx + r14 + 0x30]
    132f:      	vmovss	xmm1, dword ptr [rcx + r14 + 0x34]
    1336:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x30], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    133e:      	vmovss	xmm2, dword ptr [rcx + r14 + 0x38]
    1345:      	mov	r10, qword ptr [rsp + 0x30]
    134a:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x30]
    1351:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x34]
    1358:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x38]
    135f:      	mov	r15, qword ptr [rsp + 0x68]
    1364:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x30], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    136c:      	mov	rax, qword ptr [rsp + 0x70]
    1371:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rax + 0x30], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    1379:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x34], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1381:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x30], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1389:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x34], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    1391:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rax + 0x34], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1399:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x38], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    13a1:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x34], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    13a9:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x38], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    13b1:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rax + 0x38], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    13b9:      	vmovss	xmm6, dword ptr [rcx + r14 + 0xb4]
    13c3:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x38], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    13cb:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xb4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    13d6:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rax + 0xb4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    13e1:      	vmovss	xmm7, dword ptr [rcx + r10 + 0xb4]
    13eb:      	mov	rsi, qword ptr [rsp + 0x40]
    13f0:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x30], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    13f8:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xb4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1403:      	mov	r9, qword ptr [rsp + 0x28]
    1408:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x30], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1410:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r13 + 0xb4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    141b:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x34], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1423:      	vmovss	xmm8, dword ptr [rcx + r14 + 0xb8]
    142d:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x34], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    1435:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xb8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1440:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x38], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1448:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rax + 0xb8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1453:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x38], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    145b:      	vmovss	xmm5, dword ptr [rcx + r14 + 0xb0]
    1465:      	vmovss	xmm10, dword ptr [rcx + r10 + 0xb8]
    146f:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xb4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    147a:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xb8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    1485:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0xb4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1490:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xb8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    149b:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xb8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    14a6:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xb0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    14b1:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0xb8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    14bc:      	vmovss	xmm12, dword ptr [rcx + r10 + 0xb0]
    14c6:      	vinsertps	xmm13, xmm5, dword ptr [rcx + rax + 0xb0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    14d1:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    14d7:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    14dd:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xb0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    14e8:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    14ee:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    14f4:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xb0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    14ff:      	vmulps	ymm7, ymm2, ymm0
    1503:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    1509:      	mov	qword ptr [rsp + 0x78], r13
    150e:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0xb0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1519:      	vmulps	ymm8, ymm6, ymm4
    151d:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0xb0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1528:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    152e:      	vmulps	ymm3, ymm5, ymm4
    1532:      	vmovss	xmm9, dword ptr [rcx + r14 + 0xbc]
    153c:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xbc], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1547:      	vmulps	ymm10, ymm2, ymm1
    154b:      	vmulps	ymm11, ymm6, ymm1
    154f:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rax + 0xbc], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    155a:      	vsubps	ymm7, ymm7, ymm8
    155f:      	vmulps	ymm8, ymm5, ymm0
    1563:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xbc], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    156e:      	vsubps	ymm10, ymm3, ymm10
    1573:      	vmovss	xmm3, dword ptr [rcx + r10 + 0xbc]
    157d:      	mov	rsi, r10
    1580:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xbc], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    158b:      	vsubps	ymm8, ymm11, ymm8
    1590:      	vaddps	ymm3, ymm7, ymm7
    1594:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r13 + 0xbc], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    159f:      	vaddps	ymm7, ymm10, ymm10
    15a4:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0xbc], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    15af:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    15b5:      	vaddps	ymm8, ymm8, ymm8
    15ba:      	vmulps	ymm10, ymm9, ymm3
    15be:      	vmulps	ymm11, ymm9, ymm7
    15c2:      	vmulps	ymm9, ymm9, ymm8
    15c7:      	vaddps	ymm5, ymm10, ymm5
    15cb:      	vaddps	ymm6, ymm11, ymm6
    15cf:      	vmulps	ymm10, ymm8, ymm0
    15d3:      	vmulps	ymm11, ymm4, ymm7
    15d7:      	vaddps	ymm2, ymm9, ymm2
    15db:      	vsubps	ymm9, ymm10, ymm11
    15e0:      	vmulps	ymm4, ymm4, ymm3
    15e4:      	vmulps	ymm8, ymm8, ymm1
    15e8:      	vaddps	ymm5, ymm9, ymm5
    15ec:      	mov	r11, qword ptr [rsp + 0x38]
    15f1:      	vmovss	dword ptr [rdx + r11 + 0x24], xmm5
    15f8:      	mov	r10, rdi
    15fb:      	vextractps	dword ptr [rdx + rdi + 0x24], xmm5, 0x1
    1603:      	vsubps	ymm4, ymm4, ymm8
    1608:      	mov	r12, qword ptr [rsp + 0x80]
    1610:      	vextractps	dword ptr [rdx + r12 + 0x24], xmm5, 0x2
    1618:      	mov	rdi, r8
    161b:      	vextractps	dword ptr [rdx + r8 + 0x24], xmm5, 0x3
    1623:      	vextractf128	xmm5, ymm5, 0x1
    1629:      	mov	r9, qword ptr [rsp + 0x20]
    162e:      	vmovss	dword ptr [rdx + r9 + 0x24], xmm5
    1635:      	vextractps	dword ptr [rdx + rbx + 0x24], xmm5, 0x1
    163d:      	vaddps	ymm4, ymm6, ymm4
    1641:      	mov	r8, qword ptr [rsp + 0x8]
    1646:      	vextractps	dword ptr [rdx + r8 + 0x24], xmm5, 0x2
    164e:      	vmulps	ymm1, ymm1, ymm7
    1652:      	mov	r13, qword ptr [rsp + 0x10]
    1657:      	vextractps	dword ptr [rdx + r13 + 0x24], xmm5, 0x3
    165f:      	vmovss	dword ptr [rdx + r11 + 0x28], xmm4
    1666:      	vextractps	dword ptr [rdx + r10 + 0x28], xmm4, 0x1
    166e:      	vmulps	ymm0, ymm0, ymm3
    1672:      	vextractps	dword ptr [rdx + r12 + 0x28], xmm4, 0x2
    167a:      	vextractf128	xmm3, ymm4, 0x1
    1680:      	mov	rax, rdi
    1683:      	vextractps	dword ptr [rdx + rdi + 0x28], xmm4, 0x3
    168b:      	vmovss	dword ptr [rdx + r9 + 0x28], xmm3
    1692:      	vextractps	dword ptr [rdx + rbx + 0x28], xmm3, 0x1
    169a:      	vsubps	ymm0, ymm1, ymm0
    169e:      	vextractps	dword ptr [rdx + r8 + 0x28], xmm3, 0x2
    16a6:      	vaddps	ymm0, ymm2, ymm0
    16aa:      	vextractps	dword ptr [rdx + r13 + 0x28], xmm3, 0x3
    16b2:      	vmovss	dword ptr [rdx + r11 + 0x2c], xmm0
    16b9:      	vextractps	dword ptr [rdx + r10 + 0x2c], xmm0, 0x1
    16c1:      	vextractps	dword ptr [rdx + r12 + 0x2c], xmm0, 0x2
    16c9:      	vextractf128	xmm1, ymm0, 0x1
    16cf:      	vextractps	dword ptr [rdx + rax + 0x2c], xmm0, 0x3
    16d7:      	vmovss	dword ptr [rdx + r9 + 0x2c], xmm1
    16de:      	vextractps	dword ptr [rdx + rbx + 0x2c], xmm1, 0x1
    16e6:      	vextractps	dword ptr [rdx + r8 + 0x2c], xmm1, 0x2
    16ee:      	vextractps	dword ptr [rdx + r13 + 0x2c], xmm1, 0x3
    16f6:      	vmovss	xmm0, dword ptr [rcx + r14 + 0x40]
    16fd:      	vmovss	xmm1, dword ptr [rcx + r14 + 0x44]
    1704:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x40], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    170c:      	vmovss	xmm2, dword ptr [rcx + r14 + 0x48]
    1713:      	mov	rdi, r14
    1716:      	vmovss	xmm3, dword ptr [rcx + rsi + 0x40]
    171c:      	vmovss	xmm4, dword ptr [rcx + rsi + 0x44]
    1722:      	vmovss	xmm5, dword ptr [rcx + rsi + 0x48]
    1728:      	mov	r14, rsi
    172b:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x40], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    1733:      	mov	r13, qword ptr [rsp + 0x70]
    1738:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r13 + 0x40], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    1740:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x44], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1748:      	mov	r11, qword ptr [rsp + 0x78]
    174d:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0x40], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1755:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x44], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    175d:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0x44], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1765:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x48], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    176d:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r11 + 0x44], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1775:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x48], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    177d:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x48], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    1785:      	vmovss	xmm6, dword ptr [rcx + rdi + 0xc4]
    178e:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x48], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1796:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xc4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    17a1:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xc4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    17ac:      	vmovss	xmm7, dword ptr [rcx + rsi + 0xc4]
    17b5:      	mov	rsi, qword ptr [rsp + 0x40]
    17ba:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x40], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    17c2:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xc4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    17cd:      	mov	r12, qword ptr [rsp + 0x28]
    17d2:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0x40], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    17da:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0xc4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    17e5:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x44], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    17ed:      	vmovss	xmm8, dword ptr [rcx + rdi + 0xc8]
    17f6:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r12 + 0x44], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    17fe:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xc8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1809:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x48], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1811:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0xc8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    181c:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r12 + 0x48], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    1824:      	vmovss	xmm5, dword ptr [rcx + rdi + 0xc0]
    182d:      	vmovss	xmm10, dword ptr [rcx + r14 + 0xc8]
    1837:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xc4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    1842:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xc8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    184d:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r12 + 0xc4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1858:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0xc8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1863:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xc8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    186e:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xc0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1879:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r12 + 0xc8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    1884:      	vmovss	xmm12, dword ptr [rcx + r14 + 0xc0]
    188e:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r13 + 0xc0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    1899:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    189f:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    18a5:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xc0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    18b0:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    18b6:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    18bc:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xc0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    18c7:      	vmulps	ymm7, ymm2, ymm0
    18cb:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    18d1:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0xc0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    18dc:      	vmulps	ymm8, ymm6, ymm4
    18e0:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0xc0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    18eb:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    18f1:      	vmulps	ymm3, ymm5, ymm4
    18f5:      	vmovss	xmm9, dword ptr [rcx + rdi + 0xcc]
    18fe:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xcc], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1909:      	vmulps	ymm10, ymm2, ymm1
    190d:      	vmulps	ymm11, ymm6, ymm1
    1911:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r13 + 0xcc], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    191c:      	vsubps	ymm7, ymm7, ymm8
    1921:      	vmulps	ymm8, ymm5, ymm0
    1925:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xcc], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    1930:      	vsubps	ymm10, ymm3, ymm10
    1935:      	vmovss	xmm3, dword ptr [rcx + r14 + 0xcc]
    193f:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xcc], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    194a:      	vsubps	ymm8, ymm11, ymm8
    194f:      	vaddps	ymm3, ymm7, ymm7
    1953:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r11 + 0xcc], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    195e:      	vaddps	ymm7, ymm10, ymm10
    1963:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r12 + 0xcc], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    196e:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    1974:      	vaddps	ymm8, ymm8, ymm8
    1979:      	vmulps	ymm10, ymm9, ymm3
    197d:      	vmulps	ymm11, ymm9, ymm7
    1981:      	vmulps	ymm9, ymm9, ymm8
    1986:      	vaddps	ymm5, ymm10, ymm5
    198a:      	vaddps	ymm6, ymm11, ymm6
    198e:      	vmulps	ymm10, ymm8, ymm0
    1992:      	vmulps	ymm11, ymm4, ymm7
    1996:      	vaddps	ymm2, ymm9, ymm2
    199a:      	vsubps	ymm9, ymm10, ymm11
    199f:      	vmulps	ymm4, ymm4, ymm3
    19a3:      	vmulps	ymm8, ymm8, ymm1
    19a7:      	vaddps	ymm5, ymm9, ymm5
    19ab:      	mov	rdi, qword ptr [rsp + 0x38]
    19b0:      	vmovss	dword ptr [rdx + rdi + 0x30], xmm5
    19b6:      	mov	rsi, qword ptr [rsp + 0x50]
    19bb:      	vextractps	dword ptr [rdx + rsi + 0x30], xmm5, 0x1
    19c3:      	vsubps	ymm4, ymm4, ymm8
    19c8:      	mov	r12, qword ptr [rsp + 0x80]
    19d0:      	vextractps	dword ptr [rdx + r12 + 0x30], xmm5, 0x2
    19d8:      	vextractps	dword ptr [rdx + rax + 0x30], xmm5, 0x3
    19e0:      	vextractf128	xmm5, ymm5, 0x1
    19e6:      	mov	r8, qword ptr [rsp + 0x20]
    19eb:      	vmovss	dword ptr [rdx + r8 + 0x30], xmm5
    19f2:      	mov	r10, rbx
    19f5:      	vextractps	dword ptr [rdx + rbx + 0x30], xmm5, 0x1
    19fd:      	vaddps	ymm4, ymm6, ymm4
    1a01:      	mov	r15, qword ptr [rsp + 0x8]
    1a06:      	vextractps	dword ptr [rdx + r15 + 0x30], xmm5, 0x2
    1a0e:      	vmulps	ymm1, ymm1, ymm7
    1a12:      	mov	rbx, qword ptr [rsp + 0x10]
    1a17:      	vextractps	dword ptr [rdx + rbx + 0x30], xmm5, 0x3
    1a1f:      	vmovss	dword ptr [rdx + rdi + 0x34], xmm4
    1a25:      	vextractps	dword ptr [rdx + rsi + 0x34], xmm4, 0x1
    1a2d:      	vmulps	ymm0, ymm0, ymm3
    1a31:      	vextractps	dword ptr [rdx + r12 + 0x34], xmm4, 0x2
    1a39:      	vextractf128	xmm3, ymm4, 0x1
    1a3f:      	vextractps	dword ptr [rdx + rax + 0x34], xmm4, 0x3
    1a47:      	vmovss	dword ptr [rdx + r8 + 0x34], xmm3
    1a4e:      	vextractps	dword ptr [rdx + r10 + 0x34], xmm3, 0x1
    1a56:      	vsubps	ymm0, ymm1, ymm0
    1a5a:      	vextractps	dword ptr [rdx + r15 + 0x34], xmm3, 0x2
    1a62:      	vaddps	ymm0, ymm2, ymm0
    1a66:      	vextractps	dword ptr [rdx + rbx + 0x34], xmm3, 0x3
    1a6e:      	vmovss	dword ptr [rdx + rdi + 0x38], xmm0
    1a74:      	vextractps	dword ptr [rdx + rsi + 0x38], xmm0, 0x1
    1a7c:      	vextractps	dword ptr [rdx + r12 + 0x38], xmm0, 0x2
    1a84:      	vextractf128	xmm1, ymm0, 0x1
    1a8a:      	vextractps	dword ptr [rdx + rax + 0x38], xmm0, 0x3
    1a92:      	vmovss	dword ptr [rdx + r8 + 0x38], xmm1
    1a99:      	vextractps	dword ptr [rdx + r10 + 0x38], xmm1, 0x1
    1aa1:      	vextractps	dword ptr [rdx + r15 + 0x38], xmm1, 0x2
    1aa9:      	vextractps	dword ptr [rdx + rbx + 0x38], xmm1, 0x3
    1ab1:      	mov	rdi, qword ptr [rsp + 0x60]
    1ab6:      	vmovss	xmm0, dword ptr [rcx + rdi + 0x50]
    1abc:      	vmovss	xmm1, dword ptr [rcx + rdi + 0x54]
    1ac2:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x50], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    1aca:      	vmovss	xmm2, dword ptr [rcx + rdi + 0x58]
    1ad0:      	mov	r14, qword ptr [rsp + 0x30]
    1ad5:      	vmovss	xmm3, dword ptr [rcx + r14 + 0x50]
    1adc:      	vmovss	xmm4, dword ptr [rcx + r14 + 0x54]
    1ae3:      	vmovss	xmm5, dword ptr [rcx + r14 + 0x58]
    1aea:      	mov	r15, qword ptr [rsp + 0x68]
    1aef:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x50], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    1af7:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r13 + 0x50], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    1aff:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x54], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1b07:      	mov	r11, qword ptr [rsp + 0x78]
    1b0c:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0x50], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1b14:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x54], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    1b1c:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0x54], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1b24:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x58], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    1b2c:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r11 + 0x54], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1b34:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x58], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1b3c:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x58], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    1b44:      	vmovss	xmm6, dword ptr [rcx + rdi + 0xd4]
    1b4d:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x58], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1b55:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xd4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    1b60:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xd4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1b6b:      	vmovss	xmm7, dword ptr [rcx + r14 + 0xd4]
    1b75:      	mov	rsi, qword ptr [rsp + 0x40]
    1b7a:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x50], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    1b82:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xd4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1b8d:      	mov	r9, qword ptr [rsp + 0x28]
    1b92:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x50], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1b9a:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0xd4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1ba5:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x54], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1bad:      	vmovss	xmm8, dword ptr [rcx + rdi + 0xd8]
    1bb6:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x54], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    1bbe:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xd8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1bc9:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x58], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1bd1:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0xd8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1bdc:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x58], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    1be4:      	vmovss	xmm5, dword ptr [rcx + rdi + 0xd0]
    1bed:      	vmovss	xmm10, dword ptr [rcx + r14 + 0xd8]
    1bf7:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xd4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    1c02:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xd8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    1c0d:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0xd4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1c18:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0xd8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1c23:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xd8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    1c2e:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xd0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1c39:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0xd8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    1c44:      	vmovss	xmm12, dword ptr [rcx + r14 + 0xd0]
    1c4e:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r13 + 0xd0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    1c59:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    1c5f:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    1c65:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xd0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    1c70:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    1c76:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    1c7c:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xd0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    1c87:      	vmulps	ymm7, ymm2, ymm0
    1c8b:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    1c91:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0xd0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1c9c:      	vmulps	ymm8, ymm6, ymm4
    1ca0:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0xd0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1cab:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    1cb1:      	vmulps	ymm3, ymm5, ymm4
    1cb5:      	vmovss	xmm9, dword ptr [rcx + rdi + 0xdc]
    1cbe:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xdc], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1cc9:      	vmulps	ymm10, ymm2, ymm1
    1ccd:      	vmulps	ymm11, ymm6, ymm1
    1cd1:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r13 + 0xdc], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    1cdc:      	vsubps	ymm7, ymm7, ymm8
    1ce1:      	vmulps	ymm8, ymm5, ymm0
    1ce5:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xdc], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    1cf0:      	vsubps	ymm10, ymm3, ymm10
    1cf5:      	vmovss	xmm3, dword ptr [rcx + r14 + 0xdc]
    1cff:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xdc], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    1d0a:      	vsubps	ymm8, ymm11, ymm8
    1d0f:      	vaddps	ymm3, ymm7, ymm7
    1d13:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r11 + 0xdc], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    1d1e:      	vaddps	ymm7, ymm10, ymm10
    1d23:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0xdc], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    1d2e:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    1d34:      	vaddps	ymm8, ymm8, ymm8
    1d39:      	vmulps	ymm10, ymm9, ymm3
    1d3d:      	vmulps	ymm11, ymm9, ymm7
    1d41:      	vmulps	ymm9, ymm9, ymm8
    1d46:      	vaddps	ymm5, ymm10, ymm5
    1d4a:      	vaddps	ymm6, ymm11, ymm6
    1d4e:      	vmulps	ymm10, ymm8, ymm0
    1d52:      	vmulps	ymm11, ymm4, ymm7
    1d56:      	vaddps	ymm2, ymm9, ymm2
    1d5a:      	vsubps	ymm9, ymm10, ymm11
    1d5f:      	vmulps	ymm4, ymm4, ymm3
    1d63:      	vmulps	ymm8, ymm8, ymm1
    1d67:      	vaddps	ymm5, ymm9, ymm5
    1d6b:      	mov	r8, qword ptr [rsp + 0x38]
    1d70:      	vmovss	dword ptr [rdx + r8 + 0x3c], xmm5
    1d77:      	mov	rdi, qword ptr [rsp + 0x50]
    1d7c:      	vextractps	dword ptr [rdx + rdi + 0x3c], xmm5, 0x1
    1d84:      	vsubps	ymm4, ymm4, ymm8
    1d89:      	vextractps	dword ptr [rdx + r12 + 0x3c], xmm5, 0x2
    1d91:      	vextractps	dword ptr [rdx + rax + 0x3c], xmm5, 0x3
    1d99:      	vextractf128	xmm5, ymm5, 0x1
    1d9f:      	mov	r14, qword ptr [rsp + 0x20]
    1da4:      	vmovss	dword ptr [rdx + r14 + 0x3c], xmm5
    1dab:      	mov	r9, qword ptr [rsp + 0x58]
    1db0:      	vextractps	dword ptr [rdx + r9 + 0x3c], xmm5, 0x1
    1db8:      	vaddps	ymm4, ymm6, ymm4
    1dbc:      	mov	rsi, qword ptr [rsp + 0x8]
    1dc1:      	vextractps	dword ptr [rdx + rsi + 0x3c], xmm5, 0x2
    1dc9:      	vmulps	ymm1, ymm1, ymm7
    1dcd:      	mov	r11, rbx
    1dd0:      	vextractps	dword ptr [rdx + rbx + 0x3c], xmm5, 0x3
    1dd8:      	vmovss	dword ptr [rdx + r8 + 0x40], xmm4
    1ddf:      	mov	rbx, r8
    1de2:      	vextractps	dword ptr [rdx + rdi + 0x40], xmm4, 0x1
    1dea:      	vmulps	ymm0, ymm0, ymm3
    1dee:      	vextractps	dword ptr [rdx + r12 + 0x40], xmm4, 0x2
    1df6:      	vextractf128	xmm3, ymm4, 0x1
    1dfc:      	mov	r8, rax
    1dff:      	vextractps	dword ptr [rdx + rax + 0x40], xmm4, 0x3
    1e07:      	vmovss	dword ptr [rdx + r14 + 0x40], xmm3
    1e0e:      	vextractps	dword ptr [rdx + r9 + 0x40], xmm3, 0x1
    1e16:      	vsubps	ymm0, ymm1, ymm0
    1e1a:      	vextractps	dword ptr [rdx + rsi + 0x40], xmm3, 0x2
    1e22:      	vaddps	ymm0, ymm2, ymm0
    1e26:      	vextractps	dword ptr [rdx + r11 + 0x40], xmm3, 0x3
    1e2e:      	vmovss	dword ptr [rdx + rbx + 0x44], xmm0
    1e34:      	vextractps	dword ptr [rdx + rdi + 0x44], xmm0, 0x1
    1e3c:      	vextractps	dword ptr [rdx + r12 + 0x44], xmm0, 0x2
    1e44:      	vextractf128	xmm1, ymm0, 0x1
    1e4a:      	vextractps	dword ptr [rdx + rax + 0x44], xmm0, 0x3
    1e52:      	vmovss	dword ptr [rdx + r14 + 0x44], xmm1
    1e59:      	mov	rbx, r14
    1e5c:      	vextractps	dword ptr [rdx + r9 + 0x44], xmm1, 0x1
    1e64:      	vextractps	dword ptr [rdx + rsi + 0x44], xmm1, 0x2
    1e6c:      	vextractps	dword ptr [rdx + r11 + 0x44], xmm1, 0x3
    1e74:      	mov	rdi, qword ptr [rsp + 0x60]
    1e79:      	vmovss	xmm0, dword ptr [rcx + rdi + 0x60]
    1e7f:      	vmovss	xmm1, dword ptr [rcx + rdi + 0x64]
    1e85:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x60], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    1e8d:      	vmovss	xmm2, dword ptr [rcx + rdi + 0x68]
    1e93:      	mov	rax, qword ptr [rsp + 0x30]
    1e98:      	vmovss	xmm3, dword ptr [rcx + rax + 0x60]
    1e9e:      	vmovss	xmm4, dword ptr [rcx + rax + 0x64]
    1ea4:      	vmovss	xmm5, dword ptr [rcx + rax + 0x68]
    1eaa:      	mov	r12, r15
    1ead:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x60], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    1eb5:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r13 + 0x60], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    1ebd:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x64], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1ec5:      	mov	r11, qword ptr [rsp + 0x78]
    1eca:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0x60], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1ed2:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x64], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    1eda:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0x64], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1ee2:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x68], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    1eea:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r11 + 0x64], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1ef2:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x68], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1efa:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x68], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    1f02:      	vmovss	xmm6, dword ptr [rcx + rdi + 0xe4]
    1f0b:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x68], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1f13:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xe4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    1f1e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xe4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1f29:      	vmovss	xmm7, dword ptr [rcx + rax + 0xe4]
    1f32:      	mov	rsi, qword ptr [rsp + 0x40]
    1f37:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x60], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    1f3f:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xe4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1f4a:      	mov	r9, qword ptr [rsp + 0x28]
    1f4f:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x60], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1f57:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0xe4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1f62:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x64], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1f6a:      	vmovss	xmm8, dword ptr [rcx + rdi + 0xe8]
    1f73:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x64], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    1f7b:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xe8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1f86:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x68], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1f8e:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0xe8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1f99:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x68], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    1fa1:      	vmovss	xmm5, dword ptr [rcx + rdi + 0xe0]
    1faa:      	vmovss	xmm10, dword ptr [rcx + rax + 0xe8]
    1fb3:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xe4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    1fbe:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xe8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    1fc9:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0xe4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1fd4:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0xe8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1fdf:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xe8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    1fea:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xe0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1ff5:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0xe8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    2000:      	vmovss	xmm12, dword ptr [rcx + rax + 0xe0]
    2009:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r13 + 0xe0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    2014:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    201a:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    2020:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xe0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    202b:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    2031:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    2037:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xe0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    2042:      	vmulps	ymm7, ymm2, ymm0
    2046:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    204c:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0xe0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    2057:      	vmulps	ymm8, ymm6, ymm4
    205b:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0xe0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    2066:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    206c:      	vmulps	ymm3, ymm5, ymm4
    2070:      	vmovss	xmm9, dword ptr [rcx + rdi + 0xec]
    2079:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xec], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    2084:      	vmulps	ymm10, ymm2, ymm1
    2088:      	vmulps	ymm11, ymm6, ymm1
    208c:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r13 + 0xec], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    2097:      	vsubps	ymm7, ymm7, ymm8
    209c:      	vmulps	ymm8, ymm5, ymm0
    20a0:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xec], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    20ab:      	vsubps	ymm10, ymm3, ymm10
    20b0:      	vmovss	xmm3, dword ptr [rcx + rax + 0xec]
    20b9:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xec], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    20c4:      	vsubps	ymm8, ymm11, ymm8
    20c9:      	vaddps	ymm3, ymm7, ymm7
    20cd:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r11 + 0xec], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    20d8:      	vaddps	ymm7, ymm10, ymm10
    20dd:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0xec], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    20e8:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    20ee:      	vaddps	ymm8, ymm8, ymm8
    20f3:      	vmulps	ymm10, ymm9, ymm3
    20f7:      	vmulps	ymm11, ymm9, ymm7
    20fb:      	vmulps	ymm9, ymm9, ymm8
    2100:      	vaddps	ymm5, ymm10, ymm5
    2104:      	vaddps	ymm6, ymm11, ymm6
    2108:      	vmulps	ymm10, ymm8, ymm0
    210c:      	vmulps	ymm11, ymm4, ymm7
    2110:      	vaddps	ymm2, ymm9, ymm2
    2114:      	vsubps	ymm9, ymm10, ymm11
    2119:      	vmulps	ymm4, ymm4, ymm3
    211d:      	vmulps	ymm8, ymm8, ymm1
    2121:      	vaddps	ymm5, ymm9, ymm5
    2125:      	mov	rsi, qword ptr [rsp + 0x38]
    212a:      	vmovss	dword ptr [rdx + rsi + 0x48], xmm5
    2130:      	mov	r14, qword ptr [rsp + 0x50]
    2135:      	vextractps	dword ptr [rdx + r14 + 0x48], xmm5, 0x1
    213d:      	vsubps	ymm4, ymm4, ymm8
    2142:      	mov	r9, qword ptr [rsp + 0x80]
    214a:      	vextractps	dword ptr [rdx + r9 + 0x48], xmm5, 0x2
    2152:      	mov	r11, r8
    2155:      	vextractps	dword ptr [rdx + r8 + 0x48], xmm5, 0x3
    215d:      	vextractf128	xmm5, ymm5, 0x1
    2163:      	mov	r8, rbx
    2166:      	vmovss	dword ptr [rdx + rbx + 0x48], xmm5
    216c:      	mov	r15, qword ptr [rsp + 0x58]
    2171:      	vextractps	dword ptr [rdx + r15 + 0x48], xmm5, 0x1
    2179:      	vaddps	ymm4, ymm6, ymm4
    217d:      	mov	rbx, qword ptr [rsp + 0x8]
    2182:      	vextractps	dword ptr [rdx + rbx + 0x48], xmm5, 0x2
    218a:      	vmulps	ymm1, ymm1, ymm7
    218e:      	mov	rdi, qword ptr [rsp + 0x10]
    2193:      	vextractps	dword ptr [rdx + rdi + 0x48], xmm5, 0x3
    219b:      	vmovss	dword ptr [rdx + rsi + 0x4c], xmm4
    21a1:      	vextractps	dword ptr [rdx + r14 + 0x4c], xmm4, 0x1
    21a9:      	vmulps	ymm0, ymm0, ymm3
    21ad:      	vextractps	dword ptr [rdx + r9 + 0x4c], xmm4, 0x2
    21b5:      	vextractf128	xmm3, ymm4, 0x1
    21bb:      	vextractps	dword ptr [rdx + r11 + 0x4c], xmm4, 0x3
    21c3:      	vmovss	dword ptr [rdx + r8 + 0x4c], xmm3
    21ca:      	vextractps	dword ptr [rdx + r15 + 0x4c], xmm3, 0x1
    21d2:      	vsubps	ymm0, ymm1, ymm0
    21d6:      	vextractps	dword ptr [rdx + rbx + 0x4c], xmm3, 0x2
    21de:      	vaddps	ymm0, ymm2, ymm0
    21e2:      	vextractps	dword ptr [rdx + rdi + 0x4c], xmm3, 0x3
    21ea:      	vmovss	dword ptr [rdx + rsi + 0x50], xmm0
    21f0:      	vextractps	dword ptr [rdx + r14 + 0x50], xmm0, 0x1
    21f8:      	vextractps	dword ptr [rdx + r9 + 0x50], xmm0, 0x2
    2200:      	mov	rsi, r9
    2203:      	vextractf128	xmm1, ymm0, 0x1
    2209:      	vextractps	dword ptr [rdx + r11 + 0x50], xmm0, 0x3
    2211:      	vmovss	dword ptr [rdx + r8 + 0x50], xmm1
    2218:      	vextractps	dword ptr [rdx + r15 + 0x50], xmm1, 0x1
    2220:      	vextractps	dword ptr [rdx + rbx + 0x50], xmm1, 0x2
    2228:      	vextractps	dword ptr [rdx + rdi + 0x50], xmm1, 0x3
    2230:      	mov	rax, qword ptr [rsp + 0x60]
    2235:      	vmovss	xmm0, dword ptr [rcx + rax + 0x70]
    223b:      	vmovss	xmm1, dword ptr [rcx + rax + 0x74]
    2241:      	vmovss	xmm2, dword ptr [rcx + rax + 0x78]
    2247:      	vmovss	xmm3, dword ptr [rcx + rax + 0xf0]
    2250:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x70], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    2258:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x74], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    2260:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x78], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    2268:      	vmovss	xmm4, dword ptr [rcx + rax + 0xf4]
    2271:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rbp + 0xf4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    227c:      	vmovss	xmm5, dword ptr [rcx + rax + 0xf8]
    2285:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xf8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    2290:      	vinsertps	xmm3, xmm3, dword ptr [rcx + rbp + 0xf0], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    229b:      	vmovss	xmm6, dword ptr [rcx + rax + 0xfc]
    22a4:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xfc], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    22af:      	mov	rax, qword ptr [rsp + 0x30]
    22b4:      	vmovss	xmm7, dword ptr [rcx + rax + 0x70]
    22ba:      	vmovss	xmm8, dword ptr [rcx + rax + 0x74]
    22c0:      	vmovss	xmm9, dword ptr [rcx + rax + 0x78]
    22c6:      	vmovss	xmm10, dword ptr [rcx + rax + 0xf0]
    22cf:      	vmovss	xmm11, dword ptr [rcx + rax + 0xf4]
    22d8:      	vmovss	xmm12, dword ptr [rcx + rax + 0xf8]
    22e1:      	vmovss	xmm13, dword ptr [rcx + rax + 0xfc]
    22ea:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r13 + 0x70], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    22f2:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0x74], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    22fa:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x78], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    2302:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0xf4], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    230d:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0xf8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    2318:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0xf0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    2323:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xfc], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    232e:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r12 + 0x70], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    2336:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r12 + 0x74], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    233e:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r12 + 0x78], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    2346:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r12 + 0xf4], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
    2351:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r12 + 0xf8], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
    235c:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r12 + 0xf0], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
    2367:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r12 + 0xfc], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    2372:      	mov	rax, qword ptr [rsp + 0x40]
    2377:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rax + 0x70], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    237f:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rax + 0x74], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    2387:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rax + 0x78], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    238f:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rax + 0xf4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    239a:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rax + 0xf8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    23a5:      	vinsertps	xmm14, xmm3, dword ptr [rcx + rax + 0xf0], 0x30 # xmm14 = xmm3[0,1,2],mem[0]
    23b0:      	vinsertps	xmm3, xmm6, dword ptr [rcx + rax + 0xfc], 0x30 # xmm3 = xmm6[0,1,2],mem[0]
    23bb:      	mov	rax, qword ptr [rsp + 0x78]
    23c0:      	vinsertps	xmm6, xmm7, dword ptr [rcx + rax + 0x70], 0x20 # xmm6 = xmm7[0,1],mem[0],xmm7[3]
    23c8:      	vinsertps	xmm7, xmm8, dword ptr [rcx + rax + 0x74], 0x20 # xmm7 = xmm8[0,1],mem[0],xmm8[3]
    23d0:      	vinsertps	xmm8, xmm9, dword ptr [rcx + rax + 0x78], 0x20 # xmm8 = xmm9[0,1],mem[0],xmm9[3]
    23d8:      	vinsertps	xmm9, xmm11, dword ptr [rcx + rax + 0xf4], 0x20 # xmm9 = xmm11[0,1],mem[0],xmm11[3]
    23e3:      	vinsertps	xmm11, xmm12, dword ptr [rcx + rax + 0xf8], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    23ee:      	vinsertps	xmm10, xmm10, dword ptr [rcx + rax + 0xf0], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
    23f9:      	vinsertps	xmm12, xmm13, dword ptr [rcx + rax + 0xfc], 0x20 # xmm12 = xmm13[0,1],mem[0],xmm13[3]
    2404:      	mov	rax, qword ptr [rsp + 0x28]
    2409:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rax + 0x70], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    2411:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rax + 0x74], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    2419:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rax + 0x78], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    2421:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rax + 0xf4], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    242c:      	vinsertps	xmm11, xmm11, dword ptr [rcx + rax + 0xf8], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    2437:      	vinsertps	xmm10, xmm10, dword ptr [rcx + rax + 0xf0], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
    2442:      	vinsertps	xmm12, xmm12, dword ptr [rcx + rax + 0xfc], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
    244d:      	mov	r13, qword ptr [rsp + 0x18]
    2452:      	vinsertf128	ymm6, ymm6, xmm0, 0x1
    2458:      	vinsertf128	ymm7, ymm7, xmm1, 0x1
    245e:      	vinsertf128	ymm8, ymm8, xmm2, 0x1
    2464:      	vinsertf128	ymm0, ymm9, xmm4, 0x1
    246a:      	vmulps	ymm2, ymm8, ymm0
    246e:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
    2474:      	vmulps	ymm4, ymm7, ymm5
    2478:      	vmulps	ymm9, ymm6, ymm5
    247c:      	vinsertf128	ymm1, ymm10, xmm14, 0x1
    2482:      	vmulps	ymm10, ymm8, ymm1
    2486:      	vsubps	ymm2, ymm2, ymm4
    248a:      	vsubps	ymm4, ymm9, ymm10
    248f:      	vmulps	ymm9, ymm7, ymm1
    2493:      	vmulps	ymm10, ymm6, ymm0
    2497:      	vsubps	ymm9, ymm9, ymm10
    249c:      	vaddps	ymm2, ymm2, ymm2
    24a0:      	vaddps	ymm4, ymm4, ymm4
    24a4:      	vinsertf128	ymm3, ymm12, xmm3, 0x1
    24aa:      	vaddps	ymm9, ymm9, ymm9
    24af:      	vmulps	ymm10, ymm3, ymm2
    24b3:      	vmulps	ymm11, ymm3, ymm4
    24b7:      	vmulps	ymm3, ymm9, ymm3
    24bb:      	vaddps	ymm6, ymm10, ymm6
    24bf:      	vaddps	ymm7, ymm11, ymm7
    24c3:      	vmulps	ymm10, ymm9, ymm0
    24c7:      	vmulps	ymm11, ymm5, ymm4
    24cb:      	vaddps	ymm3, ymm8, ymm3
    24cf:      	vsubps	ymm8, ymm10, ymm11
    24d4:      	vmulps	ymm5, ymm5, ymm2
    24d8:      	vmulps	ymm9, ymm9, ymm1
    24dc:      	vaddps	ymm6, ymm8, ymm6
    24e0:      	mov	r10, qword ptr [rsp + 0x38]
    24e5:      	vmovss	dword ptr [rdx + r10 + 0x54], xmm6
    24ec:      	vextractps	dword ptr [rdx + r14 + 0x54], xmm6, 0x1
    24f4:      	vsubps	ymm5, ymm5, ymm9
    24f9:      	vextractps	dword ptr [rdx + r9 + 0x54], xmm6, 0x2
    2501:      	vextractps	dword ptr [rdx + r11 + 0x54], xmm6, 0x3
    2509:      	vextractf128	xmm6, ymm6, 0x1
    250f:      	mov	r8, qword ptr [rsp + 0x20]
    2514:      	vmovss	dword ptr [rdx + r8 + 0x54], xmm6
    251b:      	mov	r9, qword ptr [rsp + 0x58]
    2520:      	vextractps	dword ptr [rdx + r9 + 0x54], xmm6, 0x1
    2528:      	vaddps	ymm5, ymm7, ymm5
    252c:      	vextractps	dword ptr [rdx + rbx + 0x54], xmm6, 0x2
    2534:      	vmulps	ymm1, ymm1, ymm4
    2538:      	mov	rdi, qword ptr [rsp + 0x10]
    253d:      	vextractps	dword ptr [rdx + rdi + 0x54], xmm6, 0x3
    2545:      	vmovss	dword ptr [rdx + r10 + 0x58], xmm5
    254c:      	vextractps	dword ptr [rdx + r14 + 0x58], xmm5, 0x1
    2554:      	vmulps	ymm0, ymm0, ymm2
    2558:      	vextractps	dword ptr [rdx + rsi + 0x58], xmm5, 0x2
    2560:      	vextractf128	xmm2, ymm5, 0x1
    2566:      	vextractps	dword ptr [rdx + r11 + 0x58], xmm5, 0x3
    256e:      	vmovss	dword ptr [rdx + r8 + 0x58], xmm2
    2575:      	vextractps	dword ptr [rdx + r9 + 0x58], xmm2, 0x1
    257d:      	vsubps	ymm0, ymm1, ymm0
    2581:      	vextractps	dword ptr [rdx + rbx + 0x58], xmm2, 0x2
    2589:      	vaddps	ymm0, ymm3, ymm0
    258d:      	vextractps	dword ptr [rdx + rdi + 0x58], xmm2, 0x3
    2595:      	vmovss	dword ptr [rdx + r10 + 0x5c], xmm0
    259c:      	vextractps	dword ptr [rdx + r14 + 0x5c], xmm0, 0x1
    25a4:      	vextractps	dword ptr [rdx + rsi + 0x5c], xmm0, 0x2
    25ac:      	vextractps	dword ptr [rdx + r11 + 0x5c], xmm0, 0x3
    25b4:      	vextractf128	xmm0, ymm0, 0x1
    25ba:      	vmovss	dword ptr [rdx + r8 + 0x5c], xmm0
    25c1:      	vextractps	dword ptr [rdx + r9 + 0x5c], xmm0, 0x1
    25c9:      	vextractps	dword ptr [rdx + rbx + 0x5c], xmm0, 0x2
    25d1:      	vextractps	dword ptr [rdx + rdi + 0x5c], xmm0, 0x3
    25d9:      	add	r13, 0x8
    25dd:      	cmp	r13, qword ptr [rsp + 0x48]
    25e2:      	jne	0x6f0 <mag_rotateSSE2_Quatf8_independent+0x6f0>
    25e8:      	mov	r8, qword ptr [rsp + 0x88]
    25f0:      	cmp	r8, qword ptr [rsp + 0x48]
    25f5:      	je	0x66d <mag_rotateSSE2_Quatf8_independent+0x66d>
    25fb:      	jmp	0xa3 <mag_rotateSSE2_Quatf8_independent+0xa3>

0000000000000000 <dex_rotate_Quatf_independent>:
       0:      	sub	rsp, 0x68
       4:      	vmovaps	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovaps	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x12f <dex_rotate_Quatf_independent+0x12f>
      30:      	mov	eax, 0x8
      35:      	vmovss	xmm0, dword ptr [rip]   # 0x3d <dex_rotate_Quatf_independent+0x3d>
		0000000000000039:  IMAGE_REL_AMD64_REL32	__real@bf800000
      3d:      	nop	dword ptr [rax]
      40:      	vmovd	xmm1, dword ptr [rcx + 2*rax]
      45:      	vmovss	xmm2, dword ptr [rcx + 2*rax - 0x10]
      4b:      	vmovsd	xmm3, qword ptr [rcx + 2*rax + 0x4]
      51:      	vmovq	xmm4, xmm1              # xmm4 = xmm1[0],zero
      55:      	vshufps	xmm4, xmm4, xmm3, 0x4c  # xmm4 = xmm4[0,3],xmm3[0,1]
      5a:      	vshufps	xmm5, xmm4, xmm4, 0x78  # xmm5 = xmm4[0,2,3,1]
      5f:      	vmovss	xmm6, dword ptr [rcx + 2*rax + 0xc]
      65:      	vaddss	xmm7, xmm6, xmm6
      69:      	vmulss	xmm6, xmm6, xmm7
      6d:      	vaddss	xmm6, xmm6, xmm0
      71:      	vmulss	xmm8, xmm2, xmm6
      75:      	vmovsd	xmm9, qword ptr [rcx + 2*rax - 0xc]
      7b:      	vmovlhps	xmm10, xmm2, xmm9       # xmm10 = xmm2[0],xmm9[0]
      80:      	vshufps	xmm10, xmm10, xmm9, 0xd8 # xmm10 = xmm10[0,2],xmm9[1,3]
      86:      	vinsertps	xmm11, xmm10, dword ptr [rcx + 2*rax - 0x4], 0x30 # xmm11 = xmm10[0,1,2],mem[0]
      8e:      	vmulps	xmm5, xmm11, xmm5
      92:      	vshufpd	xmm11, xmm5, xmm5, 0x1  # xmm11 = xmm5[1,0]
      97:      	vaddps	xmm5, xmm11, xmm5
      9b:      	vmovshdup	xmm11, xmm5     # xmm11 = xmm5[1,1,3,3]
      9f:      	vaddss	xmm5, xmm11, xmm5
      a3:      	vaddss	xmm5, xmm5, xmm5
      a7:      	vmulss	xmm11, xmm1, xmm5
      ab:      	vbroadcastss	xmm6, xmm6
      b0:      	vmulps	xmm6, xmm9, xmm6
      b4:      	vmovlhps	xmm8, xmm8, xmm6        # xmm8 = xmm8[0],xmm6[0]
      b8:      	vshufps	xmm6, xmm8, xmm6, 0xd8  # xmm6 = xmm8[0,2],xmm6[1,3]
      bd:      	vbroadcastss	xmm5, xmm5
      c2:      	vmulps	xmm5, xmm3, xmm5
      c6:      	vmovlhps	xmm8, xmm11, xmm5       # xmm8 = xmm11[0],xmm5[0]
      ca:      	vshufps	xmm5, xmm8, xmm5, 0xd8  # xmm5 = xmm8[0,2],xmm5[1,3]
      cf:      	vaddps	xmm5, xmm6, xmm5
      d3:      	vinsertps	xmm1, xmm3, xmm1, 0x20 # xmm1 = xmm3[0,1],xmm1[0],xmm3[3]
      d9:      	vinsertps	xmm2, xmm9, xmm2, 0x20 # xmm2 = xmm9[0,1],xmm2[0],xmm9[3]
      df:      	vshufps	xmm3, xmm4, xmm4, 0x63  # xmm3 = xmm4[3,0,2,1]
      e4:      	vmulps	xmm2, xmm3, xmm2
      e8:      	vshufps	xmm3, xmm10, xmm10, 0xd2 # xmm3 = xmm10[2,0,1,3]
      ee:      	vmulps	xmm1, xmm1, xmm3
      f2:      	vsubps	xmm1, xmm1, xmm2
      f6:      	vmulss	xmm2, xmm7, xmm1
      fa:      	vbroadcastss	xmm3, xmm7
      ff:      	vshufps	xmm1, xmm1, xmm1, 0xe9  # xmm1 = xmm1[1,2,2,3]
     104:      	vmulps	xmm1, xmm3, xmm1
     108:      	vmovlhps	xmm2, xmm2, xmm1        # xmm2 = xmm2[0],xmm1[0]
     10c:      	vshufps	xmm1, xmm2, xmm1, 0xd8  # xmm1 = xmm2[0,2],xmm1[1,3]
     111:      	vaddps	xmm1, xmm1, xmm5
     115:      	vmovlps	qword ptr [rdx + rax - 0x8], xmm1
     11b:      	vextractps	dword ptr [rdx + rax], xmm1, 0x2
     122:      	add	rax, 0x10
     126:      	dec	r8
     129:      	jne	0x40 <dex_rotate_Quatf_independent+0x40>
     12f:      	vmovaps	xmm6, xmmword ptr [rsp]
     134:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     13a:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     140:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     146:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     14c:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     152:      	add	rsp, 0x68
     156:      	ret

0000000000000000 <mag_rotate_Quatf_independent>:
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
      52:      	je	0x16a <mag_rotate_Quatf_independent+0x16a>
      58:      	cmp	r8, 0x8
      5c:      	jb	0x82 <mag_rotate_Quatf_independent+0x82>
      5e:      	mov	rax, r8
      61:      	shl	rax, 0x5
      65:      	add	rax, rcx
      68:      	cmp	rdx, rax
      6b:      	jae	0x1bd <mag_rotate_Quatf_independent+0x1bd>
      71:      	lea	rax, [r8 + 2*r8]
      75:      	lea	rax, [rdx + 4*rax]
      79:      	cmp	rcx, rax
      7c:      	jae	0x1bd <mag_rotate_Quatf_independent+0x1bd>
      82:      	xor	eax, eax
      84:      	mov	r9, rax
      87:      	shl	r9, 0x5
      8b:      	add	rcx, r9
      8e:      	add	rcx, 0x1c
      92:      	lea	r9, [rax + 2*rax]
      96:      	lea	rdx, [rdx + 4*r9]
      9a:      	add	rdx, 0x8
      9e:      	sub	r8, rax
      a1:      	nop	word ptr cs:[rax + rax]
      b0:      	vmovss	xmm0, dword ptr [rcx - 0x14]
      b5:      	vmovss	xmm1, dword ptr [rcx - 0xc]
      ba:      	vmovsd	xmm2, qword ptr [rcx - 0x1c]
      bf:      	vmovsd	xmm3, qword ptr [rcx - 0x8]
      c4:      	vbroadcastss	xmm4, xmm2
      c9:      	vblendps	xmm4, xmm4, xmm0, 0x1   # xmm4 = xmm0[0],xmm4[1,2,3]
      cf:      	vmulps	xmm5, xmm4, xmm3
      d3:      	vinsertps	xmm4, xmm4, xmm2, 0x50 # xmm4 = xmm4[0],xmm2[1],xmm4[2,3]
      d9:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
      de:      	vmovshdup	xmm6, xmm3      # xmm6 = xmm3[1,1,3,3]
      e2:      	vinsertps	xmm6, xmm6, xmm1, 0x10 # xmm6 = xmm6[0],xmm1[0],xmm6[2,3]
      e8:      	vmulps	xmm4, xmm4, xmm6
      ec:      	vsubps	xmm4, xmm5, xmm4
      f0:      	vmovshdup	xmm5, xmm2      # xmm5 = xmm2[1,1,3,3]
      f4:      	vmulss	xmm5, xmm5, xmm1
      f8:      	vmulss	xmm7, xmm2, xmm3
      fc:      	vsubss	xmm5, xmm5, xmm7
     100:      	vaddps	xmm4, xmm4, xmm4
     104:      	vaddss	xmm5, xmm5, xmm5
     108:      	vbroadcastss	xmm7, dword ptr [rcx]
     10d:      	vmulps	xmm8, xmm7, xmm4
     111:      	vmulss	xmm7, xmm7, xmm5
     115:      	vaddps	xmm2, xmm8, xmm2
     119:      	vaddss	xmm0, xmm0, xmm7
     11d:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     121:      	vmulps	xmm7, xmm3, xmm7
     125:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     12b:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     130:      	vmulps	xmm5, xmm6, xmm5
     134:      	vsubps	xmm5, xmm7, xmm5
     138:      	vaddps	xmm2, xmm2, xmm5
     13c:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     140:      	vmulss	xmm1, xmm1, xmm5
     144:      	vmulss	xmm3, xmm3, xmm4
     148:      	vsubss	xmm1, xmm1, xmm3
     14c:      	vaddss	xmm0, xmm0, xmm1
     150:      	vmovlps	qword ptr [rdx - 0x8], xmm2
     155:      	vmovss	dword ptr [rdx], xmm0
     159:      	add	rcx, 0x20
     15d:      	add	rdx, 0xc
     161:      	dec	r8
     164:      	jne	0xb0 <mag_rotate_Quatf_independent+0xb0>
     16a:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     170:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     176:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     17c:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     182:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     188:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     18e:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     197:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     1a0:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     1a9:      	vmovaps	xmm15, xmmword ptr [rsp + 0xb0]
     1b2:      	add	rsp, 0xc8
     1b9:      	vzeroupper
     1bc:      	ret
     1bd:      	mov	rax, r8
     1c0:      	and	rax, -0x8
     1c4:      	mov	r9, rax
     1c7:      	mov	r10, rdx
     1ca:      	mov	r11, rcx
     1cd:      	nop	dword ptr [rax]
     1d0:      	vmovups	ymm0, ymmword ptr [r11 + 0x60]
     1d6:      	vmovups	ymmword ptr [rsp], ymm0
     1db:      	vmovups	ymm1, ymmword ptr [r11 + 0x40]
     1e1:      	vmovups	ymm2, ymmword ptr [r11 + 0x20]
     1e7:      	vmovups	ymm4, ymmword ptr [r11]
     1ec:      	vmovups	xmm6, xmmword ptr [r11 + 0xa0]
     1f5:      	vmovups	xmm7, xmmword ptr [r11 + 0x80]
     1fe:      	vunpcklps	xmm3, xmm7, xmm6 # xmm3 = xmm7[0],xmm6[0],xmm7[1],xmm6[1]
     202:      	vinsertf128	ymm3, ymm0, xmm3, 0x1
     208:      	vmovups	xmm8, xmmword ptr [r11 + 0xc0]
     211:      	vmovups	xmm11, xmmword ptr [r11 + 0xe0]
     21a:      	vmovlhps	xmm5, xmm11, xmm8       # xmm5 = xmm11[0],xmm8[0]
     21f:      	vshufps	xmm5, xmm5, xmm5, 0x24  # xmm5 = xmm5[0,1,2,0]
     224:      	vinsertf128	ymm5, ymm0, xmm5, 0x1
     22a:      	vblendps	ymm3, ymm3, ymm5, 0xc0  # ymm3 = ymm3[0,1,2,3,4,5],ymm5[6,7]
     230:      	vmovups	xmm13, xmmword ptr [r11]
     235:      	vmovups	xmm14, xmmword ptr [r11 + 0x20]
     23b:      	vmovups	xmm15, xmmword ptr [r11 + 0x40]
     241:      	vmovups	xmm0, xmmword ptr [r11 + 0x60]
     247:      	vmovlhps	xmm5, xmm0, xmm15       # xmm5 = xmm0[0],xmm15[0]
     24c:      	vunpcklps	xmm9, xmm13, xmm14 # xmm9 = xmm13[0],xmm14[0],xmm13[1],xmm14[1]
     251:      	vshufps	xmm5, xmm9, xmm5, 0x24  # xmm5 = xmm9[0,1],xmm5[2,0]
     256:      	vblendps	ymm3, ymm3, ymm5, 0xf   # ymm3 = ymm5[0,1,2,3],ymm3[4,5,6,7]
     25c:      	vunpcklps	xmm5, xmm8, xmm11 # xmm5 = xmm8[0],xmm11[0],xmm8[1],xmm11[1]
     261:      	vinsertf128	ymm5, ymm0, xmm5, 0x1
     267:      	vinsertps	xmm9, xmm6, xmm7, 0x4c # xmm9 = xmm7[1],xmm6[1],zero,zero
     26d:      	vinsertf128	ymm9, ymm0, xmm9, 0x1
     273:      	vblendps	ymm5, ymm9, ymm5, 0xc0  # ymm5 = ymm9[0,1,2,3,4,5],ymm5[6,7]
     279:      	vunpcklps	xmm9, xmm15, xmm0 # xmm9 = xmm15[0],xmm0[0],xmm15[1],xmm0[1]
     27d:      	vinsertps	xmm10, xmm14, xmm13, 0x4c # xmm10 = xmm13[1],xmm14[1],zero,zero
     283:      	vblendps	xmm10, xmm9, xmm10, 0x3 # xmm10 = xmm10[0,1],xmm9[2,3]
     289:      	vmovups	ymm9, ymmword ptr [r11 + 0xa0]
     292:      	vblendps	ymm5, ymm5, ymm10, 0xf  # ymm5 = ymm10[0,1,2,3],ymm5[4,5,6,7]
     298:      	vmovups	ymm10, ymmword ptr [r11 + 0x80]
     2a1:      	vinsertps	xmm8, xmm8, xmm11, 0xb3 # xmm8 = zero,zero,xmm8[2],xmm11[2]
     2a7:      	vmovups	ymm11, ymmword ptr [r11 + 0xc0]
     2b0:      	vunpckhps	xmm6, xmm7, xmm6 # xmm6 = xmm7[2],xmm6[2],xmm7[3],xmm6[3]
     2b4:      	vmovups	ymm12, ymmword ptr [r11 + 0xe0]
     2bd:      	vinsertf128	ymm7, ymm0, xmm8, 0x1
     2c3:      	vinsertf128	ymm6, ymm0, xmm6, 0x1
     2c9:      	vblendps	ymm6, ymm6, ymm7, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm7[6,7]
     2cf:      	vinsertps	xmm0, xmm15, xmm0, 0xb3 # xmm0 = zero,zero,xmm15[2],xmm0[2]
     2d5:      	vunpckhps	xmm7, xmm13, xmm14 # xmm7 = xmm13[2],xmm14[2],xmm13[3],xmm14[3]
     2da:      	vblendps	xmm0, xmm0, xmm7, 0x3   # xmm0 = xmm7[0,1],xmm0[2,3]
     2e0:      	vblendps	ymm6, ymm6, ymm0, 0xf   # ymm6 = ymm0[0,1,2,3],ymm6[4,5,6,7]
     2e6:      	vunpcklpd	ymm0, ymm12, ymm11 # ymm0 = ymm12[0],ymm11[0],ymm12[2],ymm11[2]
     2eb:      	vunpcklps	ymm7, ymm10, ymm9 # ymm7 = ymm10[0],ymm9[0],ymm10[1],ymm9[1],ymm10[4],ymm9[4],ymm10[5],ymm9[5]
     2f0:      	vshufps	ymm0, ymm7, ymm0, 0x24  # ymm0 = ymm7[0,1],ymm0[2,0],ymm7[4,5],ymm0[6,4]
     2f5:      	vunpcklps	ymm7, ymm4, ymm2 # ymm7 = ymm4[0],ymm2[0],ymm4[1],ymm2[1],ymm4[4],ymm2[4],ymm4[5],ymm2[5]
     2f9:      	vextractf128	xmm7, ymm7, 0x1
     2ff:      	vmovups	ymm15, ymmword ptr [rsp]
     304:      	vunpcklps	ymm8, ymm1, ymm15 # ymm8 = ymm1[0],ymm15[0],ymm1[1],ymm15[1],ymm1[4],ymm15[4],ymm1[5],ymm15[5]
     309:      	vpermpd	ymm8, ymm8, 0xaa        # ymm8 = ymm8[2,2,2,2]
     30f:      	vblendps	xmm7, xmm8, xmm7, 0x3   # xmm7 = xmm7[0,1],xmm8[2,3]
     315:      	vblendps	ymm7, ymm0, ymm7, 0xf   # ymm7 = ymm7[0,1,2,3],ymm0[4,5,6,7]
     31b:      	vunpcklps	ymm0, ymm11, ymm12 # ymm0 = ymm11[0],ymm12[0],ymm11[1],ymm12[1],ymm11[4],ymm12[4],ymm11[5],ymm12[5]
     320:      	vshufps	ymm8, ymm9, ymm10, 0x11 # ymm8 = ymm9[1,0],ymm10[1,0],ymm9[5,4],ymm10[5,4]
     326:      	vshufps	ymm0, ymm8, ymm0, 0xe2  # ymm0 = ymm8[2,0],ymm0[2,3],ymm8[6,4],ymm0[6,7]
     32b:      	vshufps	ymm8, ymm2, ymm4, 0x11  # ymm8 = ymm2[1,0],ymm4[1,0],ymm2[5,4],ymm4[5,4]
     330:      	vextractf128	xmm8, ymm8, 0x1
     336:      	vshufps	ymm13, ymm15, ymm1, 0x11 # ymm13 = ymm15[1,0],ymm1[1,0],ymm15[5,4],ymm1[5,4]
     33b:      	vshufps	ymm13, ymm13, ymm13, 0xe2 # ymm13 = ymm13[2,0,2,3,6,4,6,7]
     341:      	vpermpd	ymm13, ymm13, 0xaa      # ymm13 = ymm13[2,2,2,2]
     347:      	vshufps	xmm8, xmm8, xmm13, 0xe2 # xmm8 = xmm8[2,0],xmm13[2,3]
     34d:      	vblendps	ymm8, ymm0, ymm8, 0xf   # ymm8 = ymm8[0,1,2,3],ymm0[4,5,6,7]
     353:      	vunpckhpd	ymm0, ymm12, ymm11 # ymm0 = ymm12[1],ymm11[1],ymm12[3],ymm11[3]
     358:      	vunpckhps	ymm13, ymm10, ymm9 # ymm13 = ymm10[2],ymm9[2],ymm10[3],ymm9[3],ymm10[6],ymm9[6],ymm10[7],ymm9[7]
     35d:      	vshufps	ymm0, ymm13, ymm0, 0x24 # ymm0 = ymm13[0,1],ymm0[2,0],ymm13[4,5],ymm0[6,4]
     362:      	vunpckhps	ymm13, ymm4, ymm2 # ymm13 = ymm4[2],ymm2[2],ymm4[3],ymm2[3],ymm4[6],ymm2[6],ymm4[7],ymm2[7]
     366:      	vextractf128	xmm13, ymm13, 0x1
     36c:      	vunpckhps	ymm14, ymm1, ymm15 # ymm14 = ymm1[2],ymm15[2],ymm1[3],ymm15[3],ymm1[6],ymm15[6],ymm1[7],ymm15[7]
     371:      	vpermpd	ymm14, ymm14, 0xaa      # ymm14 = ymm14[2,2,2,2]
     377:      	vblendps	xmm13, xmm14, xmm13, 0x3 # xmm13 = xmm13[0,1],xmm14[2,3]
     37d:      	vblendps	ymm13, ymm0, ymm13, 0xf # ymm13 = ymm13[0,1,2,3],ymm0[4,5,6,7]
     383:      	vunpckhps	ymm0, ymm11, ymm12 # ymm0 = ymm11[2],ymm12[2],ymm11[3],ymm12[3],ymm11[6],ymm12[6],ymm11[7],ymm12[7]
     388:      	vshufps	ymm9, ymm9, ymm10, 0x33 # ymm9 = ymm9[3,0],ymm10[3,0],ymm9[7,4],ymm10[7,4]
     38e:      	vshufps	ymm0, ymm9, ymm0, 0xe2  # ymm0 = ymm9[2,0],ymm0[2,3],ymm9[6,4],ymm0[6,7]
     393:      	vshufps	ymm2, ymm2, ymm4, 0x33  # ymm2 = ymm2[3,0],ymm4[3,0],ymm2[7,4],ymm4[7,4]
     398:      	vextractf128	xmm2, ymm2, 0x1
     39e:      	vshufps	ymm1, ymm15, ymm1, 0x33 # ymm1 = ymm15[3,0],ymm1[3,0],ymm15[7,4],ymm1[7,4]
     3a3:      	vshufps	ymm1, ymm1, ymm1, 0xe2  # ymm1 = ymm1[2,0,2,3,6,4,6,7]
     3a8:      	vpermpd	ymm1, ymm1, 0xaa        # ymm1 = ymm1[2,2,2,2]
     3ae:      	vshufps	xmm1, xmm2, xmm1, 0xe2  # xmm1 = xmm2[2,0],xmm1[2,3]
     3b3:      	vblendps	ymm0, ymm0, ymm1, 0xf   # ymm0 = ymm1[0,1,2,3],ymm0[4,5,6,7]
     3b9:      	vmulps	ymm1, ymm8, ymm6
     3bd:      	vmulps	ymm2, ymm13, ymm5
     3c1:      	vsubps	ymm1, ymm1, ymm2
     3c5:      	vmulps	ymm2, ymm13, ymm3
     3c9:      	vmulps	ymm4, ymm6, ymm7
     3cd:      	vsubps	ymm2, ymm2, ymm4
     3d1:      	vmulps	ymm4, ymm5, ymm7
     3d5:      	vmulps	ymm9, ymm8, ymm3
     3d9:      	vsubps	ymm4, ymm4, ymm9
     3de:      	vaddps	ymm1, ymm1, ymm1
     3e2:      	vaddps	ymm2, ymm2, ymm2
     3e6:      	vaddps	ymm4, ymm4, ymm4
     3ea:      	vmulps	ymm9, ymm0, ymm1
     3ee:      	vaddps	ymm3, ymm9, ymm3
     3f2:      	vmulps	ymm9, ymm0, ymm2
     3f6:      	vmulps	ymm0, ymm0, ymm4
     3fa:      	vaddps	ymm5, ymm9, ymm5
     3fe:      	vaddps	ymm0, ymm6, ymm0
     402:      	vmulps	ymm6, ymm8, ymm4
     406:      	vmulps	ymm9, ymm13, ymm2
     40a:      	vsubps	ymm6, ymm6, ymm9
     40f:      	vaddps	ymm3, ymm3, ymm6
     413:      	vmulps	ymm6, ymm13, ymm1
     417:      	vmulps	ymm4, ymm7, ymm4
     41b:      	vsubps	ymm4, ymm6, ymm4
     41f:      	vaddps	ymm4, ymm5, ymm4
     423:      	vmulps	ymm2, ymm7, ymm2
     427:      	vmulps	ymm1, ymm8, ymm1
     42b:      	vsubps	ymm1, ymm2, ymm1
     42f:      	vaddps	ymm0, ymm0, ymm1
     433:      	vpermpd	ymm1, ymm3, 0x60        # ymm1 = ymm3[0,0,2,1]
     439:      	vshufps	xmm2, xmm4, xmm4, 0xa1  # xmm2 = xmm4[1,0,2,2]
     43e:      	vpermpd	ymm2, ymm2, 0x44        # ymm2 = ymm2[0,1,0,1]
     444:      	vblendps	ymm1, ymm1, ymm2, 0x92  # ymm1 = ymm1[0],ymm2[1],ymm1[2,3],ymm2[4],ymm1[5,6],ymm2[7]
     44a:      	vbroadcastsd	ymm2, xmm0
     44f:      	vblendps	ymm1, ymm1, ymm2, 0x24  # ymm1 = ymm1[0,1],ymm2[2],ymm1[3,4],ymm2[5],ymm1[6,7]
     455:      	vpermpd	ymm2, ymm3, 0xff        # ymm2 = ymm3[3,3,3,3]
     45b:      	vshufps	ymm5, ymm4, ymm4, 0xf9  # ymm5 = ymm4[1,2,3,3,5,6,7,7]
     460:      	vpermpd	ymm5, ymm5, 0xea        # ymm5 = ymm5[2,2,2,3]
     466:      	vblendps	ymm2, ymm5, ymm2, 0x24  # ymm2 = ymm5[0,1],ymm2[2],ymm5[3,4],ymm2[5],ymm5[6,7]
     46c:      	vpermpd	ymm5, ymm0, 0xf6        # ymm5 = ymm0[2,1,3,3]
     472:      	vblendps	ymm2, ymm2, ymm5, 0x92  # ymm2 = ymm2[0],ymm5[1],ymm2[2,3],ymm5[4],ymm2[5,6],ymm5[7]
     478:      	vshufps	ymm4, ymm4, ymm4, 0xf0  # ymm4 = ymm4[0,0,3,3,4,4,7,7]
     47d:      	vshufpd	ymm3, ymm3, ymm3, 0x1   # ymm3 = ymm3[1,0,2,2]
     482:      	vblendps	ymm3, ymm3, ymm4, 0x24  # ymm3 = ymm3[0,1],ymm4[2],ymm3[3,4],ymm4[5],ymm3[6,7]
     488:      	vshufpd	ymm0, ymm0, ymm0, 0x3   # ymm0 = ymm0[1,1,2,2]
     48d:      	vblendps	ymm0, ymm3, ymm0, 0x49  # ymm0 = ymm0[0],ymm3[1,2],ymm0[3],ymm3[4,5],ymm0[6],ymm3[7]
     493:      	vmovups	ymmword ptr [r10 + 0x20], ymm0
     499:      	vmovups	ymmword ptr [r10 + 0x40], ymm2
     49f:      	vmovups	ymmword ptr [r10], ymm1
     4a4:      	add	r11, 0x100
     4ab:      	add	r10, 0x60
     4af:      	add	r9, -0x8
     4b3:      	jne	0x1d0 <mag_rotate_Quatf_independent+0x1d0>
     4b9:      	cmp	r8, rax
     4bc:      	je	0x16a <mag_rotate_Quatf_independent+0x16a>
     4c2:      	jmp	0x84 <mag_rotate_Quatf_independent+0x84>

0000000000000000 <dex_inverse_Quatf8_independent>:
       0:      	sub	rsp, 0x18
       4:      	vmovaps	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0x8f <dex_inverse_Quatf8_independent+0x8f>
      12:      	mov	eax, 0x60
      17:      	vbroadcastss	ymm0, dword ptr [rip] # 0x20 <dex_inverse_Quatf8_independent+0x20>
		000000000000001c:  IMAGE_REL_AMD64_REL32	__real@80000000
      20:      	vmovaps	ymm1, ymmword ptr [rcx + rax - 0x60]
      26:      	vmovaps	ymm2, ymmword ptr [rcx + rax - 0x40]
      2c:      	vmovaps	ymm3, ymmword ptr [rcx + rax - 0x20]
      32:      	vmovaps	ymm4, ymmword ptr [rcx + rax]
      37:      	vxorps	ymm5, ymm1, ymm0
      3b:      	vmulps	ymm1, ymm1, ymm1
      3f:      	vmulps	ymm6, ymm2, ymm2
      43:      	vaddps	ymm1, ymm6, ymm1
      47:      	vmulps	ymm6, ymm3, ymm3
      4b:      	vaddps	ymm1, ymm6, ymm1
      4f:      	vmulps	ymm6, ymm4, ymm4
      53:      	vaddps	ymm1, ymm6, ymm1
      57:      	vdivps	ymm5, ymm5, ymm1
      5b:      	vxorps	ymm2, ymm2, ymm0
      5f:      	vdivps	ymm2, ymm2, ymm1
      63:      	vxorps	ymm3, ymm3, ymm0
      67:      	vdivps	ymm3, ymm3, ymm1
      6b:      	vdivps	ymm1, ymm4, ymm1
      6f:      	vmovaps	ymmword ptr [rdx + rax - 0x60], ymm5
      75:      	vmovaps	ymmword ptr [rdx + rax - 0x40], ymm2
      7b:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm3
      81:      	vmovaps	ymmword ptr [rdx + rax], ymm1
      86:      	sub	rax, -0x80
      8a:      	dec	r8
      8d:      	jne	0x20 <dex_inverse_Quatf8_independent+0x20>
      8f:      	vmovaps	xmm6, xmmword ptr [rsp]
      94:      	add	rsp, 0x18
      98:      	vzeroupper
      9b:      	ret

0000000000000000 <mag_inverse_Quatf8_independent>:
       0:      	sub	rsp, 0x48
       4:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
       a:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      10:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      16:      	vmovaps	xmmword ptr [rsp], xmm6
      1b:      	test	r8, r8
      1e:      	je	0x313 <mag_inverse_Quatf8_independent+0x313>
      24:      	cmp	r8, 0x8
      28:      	jb	0x4e <mag_inverse_Quatf8_independent+0x4e>
      2a:      	mov	rax, r8
      2d:      	shl	rax, 0x7
      31:      	lea	r9, [rdx + rax]
      35:      	add	rax, rcx
      38:      	cmp	rdx, rax
      3b:      	setb	al
      3e:      	cmp	rcx, r9
      41:      	setb	r9b
      45:      	test	al, r9b
      48:      	je	0x332 <mag_inverse_Quatf8_independent+0x332>
      4e:      	xor	eax, eax
      50:      	sub	r8, rax
      53:      	shl	rax, 0x7
      57:      	vbroadcastss	xmm0, dword ptr [rip] # 0x60 <mag_inverse_Quatf8_independent+0x60>
		000000000000005c:  IMAGE_REL_AMD64_REL32	__real@80000000
      60:      	vmovss	xmm1, dword ptr [rcx + rax + 0x8]
      66:      	vmovss	xmm2, dword ptr [rcx + rax + 0xc]
      6c:      	vmulss	xmm3, xmm1, xmm1
      70:      	vmulss	xmm4, xmm2, xmm2
      74:      	vmovsd	xmm5, qword ptr [rcx + rax]
      79:      	vmulps	xmm6, xmm5, xmm5
      7d:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
      81:      	vaddss	xmm6, xmm6, xmm7
      85:      	vaddss	xmm3, xmm6, xmm3
      89:      	vaddss	xmm3, xmm3, xmm4
      8d:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
      91:      	vxorps	xmm1, xmm1, xmm0
      95:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
      9b:      	vxorps	xmm2, xmm5, xmm0
      9f:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
      a5:      	vbroadcastss	xmm2, xmm3
      aa:      	vdivps	xmm1, xmm1, xmm2
      ae:      	vmovups	xmmword ptr [rdx + rax], xmm1
      b3:      	vmovss	xmm1, dword ptr [rcx + rax + 0x18]
      b9:      	vmovss	xmm2, dword ptr [rcx + rax + 0x1c]
      bf:      	vmulss	xmm3, xmm1, xmm1
      c3:      	vmulss	xmm4, xmm2, xmm2
      c7:      	vmovsd	xmm5, qword ptr [rcx + rax + 0x10]
      cd:      	vmulps	xmm6, xmm5, xmm5
      d1:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
      d5:      	vaddss	xmm6, xmm6, xmm7
      d9:      	vaddss	xmm3, xmm6, xmm3
      dd:      	vaddss	xmm3, xmm3, xmm4
      e1:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
      e5:      	vxorps	xmm1, xmm1, xmm0
      e9:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
      ef:      	vxorps	xmm2, xmm5, xmm0
      f3:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
      f9:      	vbroadcastss	xmm2, xmm3
      fe:      	vdivps	xmm1, xmm1, xmm2
     102:      	vmovups	xmmword ptr [rdx + rax + 0x10], xmm1
     108:      	vmovss	xmm1, dword ptr [rcx + rax + 0x28]
     10e:      	vmovss	xmm2, dword ptr [rcx + rax + 0x2c]
     114:      	vmulss	xmm3, xmm1, xmm1
     118:      	vmulss	xmm4, xmm2, xmm2
     11c:      	vmovsd	xmm5, qword ptr [rcx + rax + 0x20]
     122:      	vmulps	xmm6, xmm5, xmm5
     126:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
     12a:      	vaddss	xmm6, xmm6, xmm7
     12e:      	vaddss	xmm3, xmm6, xmm3
     132:      	vaddss	xmm3, xmm3, xmm4
     136:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
     13a:      	vxorps	xmm1, xmm1, xmm0
     13e:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
     144:      	vxorps	xmm2, xmm5, xmm0
     148:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
     14e:      	vbroadcastss	xmm2, xmm3
     153:      	vdivps	xmm1, xmm1, xmm2
     157:      	vmovups	xmmword ptr [rdx + rax + 0x20], xmm1
     15d:      	vmovss	xmm1, dword ptr [rcx + rax + 0x38]
     163:      	vmovss	xmm2, dword ptr [rcx + rax + 0x3c]
     169:      	vmulss	xmm3, xmm1, xmm1
     16d:      	vmulss	xmm4, xmm2, xmm2
     171:      	vmovsd	xmm5, qword ptr [rcx + rax + 0x30]
     177:      	vmulps	xmm6, xmm5, xmm5
     17b:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
     17f:      	vaddss	xmm6, xmm6, xmm7
     183:      	vaddss	xmm3, xmm6, xmm3
     187:      	vaddss	xmm3, xmm3, xmm4
     18b:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
     18f:      	vxorps	xmm1, xmm1, xmm0
     193:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
     199:      	vxorps	xmm2, xmm5, xmm0
     19d:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
     1a3:      	vbroadcastss	xmm2, xmm3
     1a8:      	vdivps	xmm1, xmm1, xmm2
     1ac:      	vmovups	xmmword ptr [rdx + rax + 0x30], xmm1
     1b2:      	vmovss	xmm1, dword ptr [rcx + rax + 0x48]
     1b8:      	vmovss	xmm2, dword ptr [rcx + rax + 0x4c]
     1be:      	vmulss	xmm3, xmm1, xmm1
     1c2:      	vmulss	xmm4, xmm2, xmm2
     1c6:      	vmovsd	xmm5, qword ptr [rcx + rax + 0x40]
     1cc:      	vmulps	xmm6, xmm5, xmm5
     1d0:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
     1d4:      	vaddss	xmm6, xmm6, xmm7
     1d8:      	vaddss	xmm3, xmm6, xmm3
     1dc:      	vaddss	xmm3, xmm3, xmm4
     1e0:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
     1e4:      	vxorps	xmm1, xmm1, xmm0
     1e8:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
     1ee:      	vxorps	xmm2, xmm5, xmm0
     1f2:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
     1f8:      	vbroadcastss	xmm2, xmm3
     1fd:      	vdivps	xmm1, xmm1, xmm2
     201:      	vmovups	xmmword ptr [rdx + rax + 0x40], xmm1
     207:      	vmovss	xmm1, dword ptr [rcx + rax + 0x58]
     20d:      	vmovss	xmm2, dword ptr [rcx + rax + 0x5c]
     213:      	vmulss	xmm3, xmm1, xmm1
     217:      	vmulss	xmm4, xmm2, xmm2
     21b:      	vmovsd	xmm5, qword ptr [rcx + rax + 0x50]
     221:      	vmulps	xmm6, xmm5, xmm5
     225:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
     229:      	vaddss	xmm6, xmm6, xmm7
     22d:      	vaddss	xmm3, xmm6, xmm3
     231:      	vaddss	xmm3, xmm3, xmm4
     235:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
     239:      	vxorps	xmm1, xmm1, xmm0
     23d:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
     243:      	vxorps	xmm2, xmm5, xmm0
     247:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
     24d:      	vbroadcastss	xmm2, xmm3
     252:      	vdivps	xmm1, xmm1, xmm2
     256:      	vmovups	xmmword ptr [rdx + rax + 0x50], xmm1
     25c:      	vmovss	xmm1, dword ptr [rcx + rax + 0x68]
     262:      	vmovss	xmm2, dword ptr [rcx + rax + 0x6c]
     268:      	vmulss	xmm3, xmm1, xmm1
     26c:      	vmulss	xmm4, xmm2, xmm2
     270:      	vmovsd	xmm5, qword ptr [rcx + rax + 0x60]
     276:      	vmulps	xmm6, xmm5, xmm5
     27a:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
     27e:      	vaddss	xmm6, xmm6, xmm7
     282:      	vaddss	xmm3, xmm6, xmm3
     286:      	vaddss	xmm3, xmm3, xmm4
     28a:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
     28e:      	vxorps	xmm1, xmm1, xmm0
     292:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
     298:      	vxorps	xmm2, xmm5, xmm0
     29c:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
     2a2:      	vbroadcastss	xmm2, xmm3
     2a7:      	vdivps	xmm1, xmm1, xmm2
     2ab:      	vmovups	xmmword ptr [rdx + rax + 0x60], xmm1
     2b1:      	vmovss	xmm1, dword ptr [rcx + rax + 0x78]
     2b7:      	vmovss	xmm2, dword ptr [rcx + rax + 0x7c]
     2bd:      	vmulss	xmm3, xmm1, xmm1
     2c1:      	vmulss	xmm4, xmm2, xmm2
     2c5:      	vmovsd	xmm5, qword ptr [rcx + rax + 0x70]
     2cb:      	vmulps	xmm6, xmm5, xmm5
     2cf:      	vmovshdup	xmm7, xmm6      # xmm7 = xmm6[1,1,3,3]
     2d3:      	vaddss	xmm6, xmm6, xmm7
     2d7:      	vaddss	xmm3, xmm6, xmm3
     2db:      	vaddss	xmm3, xmm3, xmm4
     2df:      	vmovddup	xmm1, xmm1              # xmm1 = xmm1[0,0]
     2e3:      	vxorps	xmm1, xmm1, xmm0
     2e7:      	vinsertps	xmm1, xmm1, xmm2, 0x30 # xmm1 = xmm1[0,1,2],xmm2[0]
     2ed:      	vxorps	xmm2, xmm5, xmm0
     2f1:      	vblendps	xmm1, xmm1, xmm2, 0x3   # xmm1 = xmm2[0,1],xmm1[2,3]
     2f7:      	vbroadcastss	xmm2, xmm3
     2fc:      	vdivps	xmm1, xmm1, xmm2
     300:      	vmovups	xmmword ptr [rdx + rax + 0x70], xmm1
     306:      	sub	rax, -0x80
     30a:      	dec	r8
     30d:      	jne	0x60 <mag_inverse_Quatf8_independent+0x60>
     313:      	vmovaps	xmm6, xmmword ptr [rsp]
     318:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     31e:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     324:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     32a:      	add	rsp, 0x48
     32e:      	vzeroupper
     331:      	ret
     332:      	mov	rax, r8
     335:      	and	rax, -0x8
     339:      	xor	r9d, r9d
     33c:      	vbroadcastss	ymm0, dword ptr [rip] # 0x345 <mag_inverse_Quatf8_independent+0x345>
		0000000000000341:  IMAGE_REL_AMD64_REL32	__real@80000000
     345:      	nop	word ptr cs:[rax + rax]
     350:      	mov	r10, r9
     353:      	shl	r10, 0x7
     357:      	vmovss	xmm1, dword ptr [rcx + r10 + 0x200]
     361:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x280], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     36c:      	vmovss	xmm2, dword ptr [rcx + r10]
     372:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x80], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     37d:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x300], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     388:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x4]
     38f:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x204]
     399:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x100], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     3a4:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x284], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     3af:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x380], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     3ba:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x304], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     3c5:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x180], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     3d0:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x84], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     3db:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x384], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     3e6:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x104], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     3f1:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x184], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     3fc:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x8]
     403:      	vmovss	xmm6, dword ptr [rcx + r10 + 0x208]
     40d:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x288], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
     418:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x88], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     423:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x308], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     42e:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x108], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     439:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x388], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     444:      	vmovss	xmm7, dword ptr [rcx + r10 + 0xc]
     44b:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x188], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     456:      	vmovss	xmm8, dword ptr [rcx + r10 + 0x20c]
     460:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x28c], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     46b:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x30c], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     476:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x8c], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     481:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x38c], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     48c:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x10c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     497:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     49d:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
     4a3:      	vinsertps	xmm3, xmm7, dword ptr [rcx + r10 + 0x18c], 0x30 # xmm3 = xmm7[0,1,2],mem[0]
     4ae:      	vinsertf128	ymm4, ymm5, xmm6, 0x1
     4b4:      	vinsertf128	ymm7, ymm3, xmm8, 0x1
     4ba:      	vmulps	ymm3, ymm1, ymm1
     4be:      	vmulps	ymm5, ymm2, ymm2
     4c2:      	vaddps	ymm3, ymm3, ymm5
     4c6:      	vmulps	ymm5, ymm4, ymm4
     4ca:      	vaddps	ymm3, ymm3, ymm5
     4ce:      	vmulps	ymm5, ymm7, ymm7
     4d2:      	vxorps	ymm1, ymm1, ymm0
     4d6:      	vaddps	ymm8, ymm3, ymm5
     4da:      	vdivps	ymm3, ymm1, ymm8
     4df:      	vxorps	ymm1, ymm2, ymm0
     4e3:      	vdivps	ymm5, ymm1, ymm8
     4e8:      	vxorps	ymm1, ymm4, ymm0
     4ec:      	vdivps	ymm6, ymm1, ymm8
     4f1:      	vdivps	ymm4, ymm7, ymm8
     4f6:      	vmovss	dword ptr [rdx + r10], xmm3
     4fc:      	vextractf128	xmm1, ymm3, 0x1
     502:      	vmovss	dword ptr [rdx + r10 + 0x200], xmm1
     50c:      	vmovss	dword ptr [rdx + r10 + 0x4], xmm5
     513:      	vextractf128	xmm2, ymm5, 0x1
     519:      	vmovss	dword ptr [rdx + r10 + 0x204], xmm2
     523:      	vextractf128	xmm7, ymm6, 0x1
     529:      	vmovss	dword ptr [rdx + r10 + 0x8], xmm6
     530:      	vmovss	dword ptr [rdx + r10 + 0x208], xmm7
     53a:      	vmovss	dword ptr [rdx + r10 + 0xc], xmm4
     541:      	vinsertps	xmm8, xmm5, xmm3, 0x4c # xmm8 = xmm3[1],xmm5[1],zero,zero
     547:      	vshufps	xmm8, xmm8, xmm6, 0xd4  # xmm8 = xmm8[0,1],xmm6[1,3]
     54c:      	vinsertps	xmm8, xmm8, xmm4, 0x70 # xmm8 = xmm8[0,1,2],xmm4[1]
     552:      	vunpckhps	xmm9, xmm3, xmm5 # xmm9 = xmm3[2],xmm5[2],xmm3[3],xmm5[3]
     556:      	vblendps	xmm9, xmm6, xmm9, 0x3   # xmm9 = xmm9[0,1],xmm6[2,3]
     55c:      	vmovups	xmmword ptr [rdx + r10 + 0x80], xmm8
     566:      	vinsertps	xmm8, xmm9, xmm4, 0xb0 # xmm8 = xmm9[0,1,2],xmm4[2]
     56c:      	vshufps	xmm3, xmm5, xmm3, 0x33  # xmm3 = xmm5[3,0],xmm3[3,0]
     571:      	vshufps	xmm3, xmm3, xmm6, 0xf2  # xmm3 = xmm3[2,0],xmm6[3,3]
     576:      	vmovups	xmmword ptr [rdx + r10 + 0x100], xmm8
     580:      	vblendps	xmm3, xmm3, xmm4, 0x8   # xmm3 = xmm3[0,1,2],xmm4[3]
     586:      	vmovups	xmmword ptr [rdx + r10 + 0x180], xmm3
     590:      	vextractf128	xmm3, ymm4, 0x1
     596:      	vmovss	dword ptr [rdx + r10 + 0x20c], xmm3
     5a0:      	vinsertps	xmm4, xmm2, xmm1, 0x4c # xmm4 = xmm1[1],xmm2[1],zero,zero
     5a6:      	vshufps	xmm4, xmm4, xmm7, 0xd4  # xmm4 = xmm4[0,1],xmm7[1,3]
     5ab:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     5b1:      	vmovups	xmmword ptr [rdx + r10 + 0x280], xmm4
     5bb:      	vunpckhps	xmm4, xmm1, xmm2 # xmm4 = xmm1[2],xmm2[2],xmm1[3],xmm2[3]
     5bf:      	vblendps	xmm4, xmm7, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm7[2,3]
     5c5:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     5cb:      	vmovups	xmmword ptr [rdx + r10 + 0x300], xmm4
     5d5:      	vshufps	xmm1, xmm2, xmm1, 0x33  # xmm1 = xmm2[3,0],xmm1[3,0]
     5da:      	vshufps	xmm1, xmm1, xmm7, 0xf2  # xmm1 = xmm1[2,0],xmm7[3,3]
     5df:      	vblendps	xmm1, xmm1, xmm3, 0x8   # xmm1 = xmm1[0,1,2],xmm3[3]
     5e5:      	vmovups	xmmword ptr [rdx + r10 + 0x380], xmm1
     5ef:      	vmovss	xmm1, dword ptr [rcx + r10 + 0x210]
     5f9:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x290], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     604:      	vmovss	xmm2, dword ptr [rcx + r10 + 0x10]
     60b:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x90], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     616:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x310], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     621:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x14]
     628:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x214]
     632:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x110], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     63d:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x294], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     648:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x390], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     653:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x314], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     65e:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x190], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     669:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x94], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     674:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x394], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     67f:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x114], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     68a:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x194], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     695:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x18]
     69c:      	vmovss	xmm6, dword ptr [rcx + r10 + 0x218]
     6a6:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x298], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
     6b1:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x98], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     6bc:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x318], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     6c7:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x118], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     6d2:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x398], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     6dd:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x1c]
     6e4:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x198], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     6ef:      	vmovss	xmm8, dword ptr [rcx + r10 + 0x21c]
     6f9:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x29c], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     704:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x31c], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     70f:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x9c], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     71a:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x39c], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     725:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x11c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     730:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     736:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
     73c:      	vinsertps	xmm3, xmm7, dword ptr [rcx + r10 + 0x19c], 0x30 # xmm3 = xmm7[0,1,2],mem[0]
     747:      	vinsertf128	ymm4, ymm5, xmm6, 0x1
     74d:      	vinsertf128	ymm7, ymm3, xmm8, 0x1
     753:      	vmulps	ymm3, ymm1, ymm1
     757:      	vmulps	ymm5, ymm2, ymm2
     75b:      	vaddps	ymm3, ymm3, ymm5
     75f:      	vmulps	ymm5, ymm4, ymm4
     763:      	vaddps	ymm3, ymm3, ymm5
     767:      	vmulps	ymm5, ymm7, ymm7
     76b:      	vxorps	ymm1, ymm1, ymm0
     76f:      	vaddps	ymm8, ymm3, ymm5
     773:      	vdivps	ymm3, ymm1, ymm8
     778:      	vxorps	ymm1, ymm2, ymm0
     77c:      	vdivps	ymm5, ymm1, ymm8
     781:      	vxorps	ymm1, ymm4, ymm0
     785:      	vdivps	ymm6, ymm1, ymm8
     78a:      	vdivps	ymm4, ymm7, ymm8
     78f:      	vmovss	dword ptr [rdx + r10 + 0x10], xmm3
     796:      	vextractf128	xmm1, ymm3, 0x1
     79c:      	vmovss	dword ptr [rdx + r10 + 0x210], xmm1
     7a6:      	vmovss	dword ptr [rdx + r10 + 0x14], xmm5
     7ad:      	vextractf128	xmm2, ymm5, 0x1
     7b3:      	vmovss	dword ptr [rdx + r10 + 0x214], xmm2
     7bd:      	vextractf128	xmm7, ymm6, 0x1
     7c3:      	vmovss	dword ptr [rdx + r10 + 0x18], xmm6
     7ca:      	vmovss	dword ptr [rdx + r10 + 0x218], xmm7
     7d4:      	vmovss	dword ptr [rdx + r10 + 0x1c], xmm4
     7db:      	vinsertps	xmm8, xmm5, xmm3, 0x4c # xmm8 = xmm3[1],xmm5[1],zero,zero
     7e1:      	vshufps	xmm8, xmm8, xmm6, 0xd4  # xmm8 = xmm8[0,1],xmm6[1,3]
     7e6:      	vinsertps	xmm8, xmm8, xmm4, 0x70 # xmm8 = xmm8[0,1,2],xmm4[1]
     7ec:      	vunpckhps	xmm9, xmm3, xmm5 # xmm9 = xmm3[2],xmm5[2],xmm3[3],xmm5[3]
     7f0:      	vblendps	xmm9, xmm6, xmm9, 0x3   # xmm9 = xmm9[0,1],xmm6[2,3]
     7f6:      	vmovups	xmmword ptr [rdx + r10 + 0x90], xmm8
     800:      	vinsertps	xmm8, xmm9, xmm4, 0xb0 # xmm8 = xmm9[0,1,2],xmm4[2]
     806:      	vshufps	xmm3, xmm5, xmm3, 0x33  # xmm3 = xmm5[3,0],xmm3[3,0]
     80b:      	vshufps	xmm3, xmm3, xmm6, 0xf2  # xmm3 = xmm3[2,0],xmm6[3,3]
     810:      	vmovups	xmmword ptr [rdx + r10 + 0x110], xmm8
     81a:      	vblendps	xmm3, xmm3, xmm4, 0x8   # xmm3 = xmm3[0,1,2],xmm4[3]
     820:      	vmovups	xmmword ptr [rdx + r10 + 0x190], xmm3
     82a:      	vextractf128	xmm3, ymm4, 0x1
     830:      	vmovss	dword ptr [rdx + r10 + 0x21c], xmm3
     83a:      	vinsertps	xmm4, xmm2, xmm1, 0x4c # xmm4 = xmm1[1],xmm2[1],zero,zero
     840:      	vshufps	xmm4, xmm4, xmm7, 0xd4  # xmm4 = xmm4[0,1],xmm7[1,3]
     845:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     84b:      	vmovups	xmmword ptr [rdx + r10 + 0x290], xmm4
     855:      	vunpckhps	xmm4, xmm1, xmm2 # xmm4 = xmm1[2],xmm2[2],xmm1[3],xmm2[3]
     859:      	vblendps	xmm4, xmm7, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm7[2,3]
     85f:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     865:      	vmovups	xmmword ptr [rdx + r10 + 0x310], xmm4
     86f:      	vshufps	xmm1, xmm2, xmm1, 0x33  # xmm1 = xmm2[3,0],xmm1[3,0]
     874:      	vshufps	xmm1, xmm1, xmm7, 0xf2  # xmm1 = xmm1[2,0],xmm7[3,3]
     879:      	vblendps	xmm1, xmm1, xmm3, 0x8   # xmm1 = xmm1[0,1,2],xmm3[3]
     87f:      	vmovups	xmmword ptr [rdx + r10 + 0x390], xmm1
     889:      	vmovss	xmm1, dword ptr [rcx + r10 + 0x220]
     893:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x2a0], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     89e:      	vmovss	xmm2, dword ptr [rcx + r10 + 0x20]
     8a5:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0xa0], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     8b0:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x320], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     8bb:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x24]
     8c2:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x224]
     8cc:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x120], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     8d7:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x2a4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     8e2:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x3a0], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     8ed:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x324], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     8f8:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x1a0], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     903:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0xa4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     90e:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x3a4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     919:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x124], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     924:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x1a4], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     92f:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x28]
     936:      	vmovss	xmm6, dword ptr [rcx + r10 + 0x228]
     940:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x2a8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
     94b:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0xa8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     956:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x328], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     961:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x128], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     96c:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x3a8], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     977:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x2c]
     97e:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x1a8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     989:      	vmovss	xmm8, dword ptr [rcx + r10 + 0x22c]
     993:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x2ac], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     99e:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x32c], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     9a9:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0xac], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     9b4:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x3ac], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     9bf:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x12c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     9ca:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     9d0:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
     9d6:      	vinsertps	xmm3, xmm7, dword ptr [rcx + r10 + 0x1ac], 0x30 # xmm3 = xmm7[0,1,2],mem[0]
     9e1:      	vinsertf128	ymm4, ymm5, xmm6, 0x1
     9e7:      	vinsertf128	ymm7, ymm3, xmm8, 0x1
     9ed:      	vmulps	ymm3, ymm1, ymm1
     9f1:      	vmulps	ymm5, ymm2, ymm2
     9f5:      	vaddps	ymm3, ymm3, ymm5
     9f9:      	vmulps	ymm5, ymm4, ymm4
     9fd:      	vaddps	ymm3, ymm3, ymm5
     a01:      	vmulps	ymm5, ymm7, ymm7
     a05:      	vxorps	ymm1, ymm1, ymm0
     a09:      	vaddps	ymm8, ymm3, ymm5
     a0d:      	vdivps	ymm3, ymm1, ymm8
     a12:      	vxorps	ymm1, ymm2, ymm0
     a16:      	vdivps	ymm5, ymm1, ymm8
     a1b:      	vxorps	ymm1, ymm4, ymm0
     a1f:      	vdivps	ymm6, ymm1, ymm8
     a24:      	vdivps	ymm4, ymm7, ymm8
     a29:      	vmovss	dword ptr [rdx + r10 + 0x20], xmm3
     a30:      	vextractf128	xmm1, ymm3, 0x1
     a36:      	vmovss	dword ptr [rdx + r10 + 0x220], xmm1
     a40:      	vmovss	dword ptr [rdx + r10 + 0x24], xmm5
     a47:      	vextractf128	xmm2, ymm5, 0x1
     a4d:      	vmovss	dword ptr [rdx + r10 + 0x224], xmm2
     a57:      	vextractf128	xmm7, ymm6, 0x1
     a5d:      	vmovss	dword ptr [rdx + r10 + 0x28], xmm6
     a64:      	vmovss	dword ptr [rdx + r10 + 0x228], xmm7
     a6e:      	vmovss	dword ptr [rdx + r10 + 0x2c], xmm4
     a75:      	vinsertps	xmm8, xmm5, xmm3, 0x4c # xmm8 = xmm3[1],xmm5[1],zero,zero
     a7b:      	vshufps	xmm8, xmm8, xmm6, 0xd4  # xmm8 = xmm8[0,1],xmm6[1,3]
     a80:      	vinsertps	xmm8, xmm8, xmm4, 0x70 # xmm8 = xmm8[0,1,2],xmm4[1]
     a86:      	vunpckhps	xmm9, xmm3, xmm5 # xmm9 = xmm3[2],xmm5[2],xmm3[3],xmm5[3]
     a8a:      	vblendps	xmm9, xmm6, xmm9, 0x3   # xmm9 = xmm9[0,1],xmm6[2,3]
     a90:      	vmovups	xmmword ptr [rdx + r10 + 0xa0], xmm8
     a9a:      	vinsertps	xmm8, xmm9, xmm4, 0xb0 # xmm8 = xmm9[0,1,2],xmm4[2]
     aa0:      	vshufps	xmm3, xmm5, xmm3, 0x33  # xmm3 = xmm5[3,0],xmm3[3,0]
     aa5:      	vshufps	xmm3, xmm3, xmm6, 0xf2  # xmm3 = xmm3[2,0],xmm6[3,3]
     aaa:      	vmovups	xmmword ptr [rdx + r10 + 0x120], xmm8
     ab4:      	vblendps	xmm3, xmm3, xmm4, 0x8   # xmm3 = xmm3[0,1,2],xmm4[3]
     aba:      	vmovups	xmmword ptr [rdx + r10 + 0x1a0], xmm3
     ac4:      	vextractf128	xmm3, ymm4, 0x1
     aca:      	vmovss	dword ptr [rdx + r10 + 0x22c], xmm3
     ad4:      	vinsertps	xmm4, xmm2, xmm1, 0x4c # xmm4 = xmm1[1],xmm2[1],zero,zero
     ada:      	vshufps	xmm4, xmm4, xmm7, 0xd4  # xmm4 = xmm4[0,1],xmm7[1,3]
     adf:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     ae5:      	vmovups	xmmword ptr [rdx + r10 + 0x2a0], xmm4
     aef:      	vunpckhps	xmm4, xmm1, xmm2 # xmm4 = xmm1[2],xmm2[2],xmm1[3],xmm2[3]
     af3:      	vblendps	xmm4, xmm7, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm7[2,3]
     af9:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     aff:      	vmovups	xmmword ptr [rdx + r10 + 0x320], xmm4
     b09:      	vshufps	xmm1, xmm2, xmm1, 0x33  # xmm1 = xmm2[3,0],xmm1[3,0]
     b0e:      	vshufps	xmm1, xmm1, xmm7, 0xf2  # xmm1 = xmm1[2,0],xmm7[3,3]
     b13:      	vblendps	xmm1, xmm1, xmm3, 0x8   # xmm1 = xmm1[0,1,2],xmm3[3]
     b19:      	vmovups	xmmword ptr [rdx + r10 + 0x3a0], xmm1
     b23:      	vmovss	xmm1, dword ptr [rcx + r10 + 0x230]
     b2d:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x2b0], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     b38:      	vmovss	xmm2, dword ptr [rcx + r10 + 0x30]
     b3f:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0xb0], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     b4a:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x330], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     b55:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x34]
     b5c:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x234]
     b66:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x130], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     b71:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x2b4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     b7c:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x3b0], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     b87:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x334], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     b92:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x1b0], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     b9d:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0xb4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     ba8:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x3b4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     bb3:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x134], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     bbe:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x1b4], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     bc9:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x38]
     bd0:      	vmovss	xmm6, dword ptr [rcx + r10 + 0x238]
     bda:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x2b8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
     be5:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0xb8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     bf0:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x338], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     bfb:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x138], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     c06:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x3b8], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     c11:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x3c]
     c18:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x1b8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     c23:      	vmovss	xmm8, dword ptr [rcx + r10 + 0x23c]
     c2d:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x2bc], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     c38:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x33c], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     c43:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0xbc], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     c4e:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x3bc], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     c59:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x13c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     c64:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     c6a:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
     c70:      	vinsertps	xmm3, xmm7, dword ptr [rcx + r10 + 0x1bc], 0x30 # xmm3 = xmm7[0,1,2],mem[0]
     c7b:      	vinsertf128	ymm4, ymm5, xmm6, 0x1
     c81:      	vinsertf128	ymm7, ymm3, xmm8, 0x1
     c87:      	vmulps	ymm3, ymm1, ymm1
     c8b:      	vmulps	ymm5, ymm2, ymm2
     c8f:      	vaddps	ymm3, ymm3, ymm5
     c93:      	vmulps	ymm5, ymm4, ymm4
     c97:      	vaddps	ymm3, ymm3, ymm5
     c9b:      	vmulps	ymm5, ymm7, ymm7
     c9f:      	vxorps	ymm1, ymm1, ymm0
     ca3:      	vaddps	ymm8, ymm3, ymm5
     ca7:      	vdivps	ymm3, ymm1, ymm8
     cac:      	vxorps	ymm1, ymm2, ymm0
     cb0:      	vdivps	ymm5, ymm1, ymm8
     cb5:      	vxorps	ymm1, ymm4, ymm0
     cb9:      	vdivps	ymm6, ymm1, ymm8
     cbe:      	vdivps	ymm4, ymm7, ymm8
     cc3:      	vmovss	dword ptr [rdx + r10 + 0x30], xmm3
     cca:      	vextractf128	xmm1, ymm3, 0x1
     cd0:      	vmovss	dword ptr [rdx + r10 + 0x230], xmm1
     cda:      	vmovss	dword ptr [rdx + r10 + 0x34], xmm5
     ce1:      	vextractf128	xmm2, ymm5, 0x1
     ce7:      	vmovss	dword ptr [rdx + r10 + 0x234], xmm2
     cf1:      	vextractf128	xmm7, ymm6, 0x1
     cf7:      	vmovss	dword ptr [rdx + r10 + 0x38], xmm6
     cfe:      	vmovss	dword ptr [rdx + r10 + 0x238], xmm7
     d08:      	vmovss	dword ptr [rdx + r10 + 0x3c], xmm4
     d0f:      	vinsertps	xmm8, xmm5, xmm3, 0x4c # xmm8 = xmm3[1],xmm5[1],zero,zero
     d15:      	vshufps	xmm8, xmm8, xmm6, 0xd4  # xmm8 = xmm8[0,1],xmm6[1,3]
     d1a:      	vinsertps	xmm8, xmm8, xmm4, 0x70 # xmm8 = xmm8[0,1,2],xmm4[1]
     d20:      	vunpckhps	xmm9, xmm3, xmm5 # xmm9 = xmm3[2],xmm5[2],xmm3[3],xmm5[3]
     d24:      	vblendps	xmm9, xmm6, xmm9, 0x3   # xmm9 = xmm9[0,1],xmm6[2,3]
     d2a:      	vmovups	xmmword ptr [rdx + r10 + 0xb0], xmm8
     d34:      	vinsertps	xmm8, xmm9, xmm4, 0xb0 # xmm8 = xmm9[0,1,2],xmm4[2]
     d3a:      	vshufps	xmm3, xmm5, xmm3, 0x33  # xmm3 = xmm5[3,0],xmm3[3,0]
     d3f:      	vshufps	xmm3, xmm3, xmm6, 0xf2  # xmm3 = xmm3[2,0],xmm6[3,3]
     d44:      	vmovups	xmmword ptr [rdx + r10 + 0x130], xmm8
     d4e:      	vblendps	xmm3, xmm3, xmm4, 0x8   # xmm3 = xmm3[0,1,2],xmm4[3]
     d54:      	vmovups	xmmword ptr [rdx + r10 + 0x1b0], xmm3
     d5e:      	vextractf128	xmm3, ymm4, 0x1
     d64:      	vmovss	dword ptr [rdx + r10 + 0x23c], xmm3
     d6e:      	vinsertps	xmm4, xmm2, xmm1, 0x4c # xmm4 = xmm1[1],xmm2[1],zero,zero
     d74:      	vshufps	xmm4, xmm4, xmm7, 0xd4  # xmm4 = xmm4[0,1],xmm7[1,3]
     d79:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     d7f:      	vmovups	xmmword ptr [rdx + r10 + 0x2b0], xmm4
     d89:      	vunpckhps	xmm4, xmm1, xmm2 # xmm4 = xmm1[2],xmm2[2],xmm1[3],xmm2[3]
     d8d:      	vblendps	xmm4, xmm7, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm7[2,3]
     d93:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     d99:      	vmovups	xmmword ptr [rdx + r10 + 0x330], xmm4
     da3:      	vshufps	xmm1, xmm2, xmm1, 0x33  # xmm1 = xmm2[3,0],xmm1[3,0]
     da8:      	vshufps	xmm1, xmm1, xmm7, 0xf2  # xmm1 = xmm1[2,0],xmm7[3,3]
     dad:      	vblendps	xmm1, xmm1, xmm3, 0x8   # xmm1 = xmm1[0,1,2],xmm3[3]
     db3:      	vmovups	xmmword ptr [rdx + r10 + 0x3b0], xmm1
     dbd:      	vmovss	xmm1, dword ptr [rcx + r10 + 0x240]
     dc7:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x2c0], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     dd2:      	vmovss	xmm2, dword ptr [rcx + r10 + 0x40]
     dd9:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0xc0], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     de4:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x340], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     def:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x44]
     df6:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x244]
     e00:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x140], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     e0b:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x2c4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     e16:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x3c0], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     e21:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x344], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     e2c:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x1c0], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     e37:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0xc4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     e42:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x3c4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     e4d:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x144], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     e58:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x1c4], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     e63:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x48]
     e6a:      	vmovss	xmm6, dword ptr [rcx + r10 + 0x248]
     e74:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x2c8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
     e7f:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0xc8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     e8a:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x348], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     e95:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x148], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     ea0:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x3c8], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     eab:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x4c]
     eb2:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x1c8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
     ebd:      	vmovss	xmm8, dword ptr [rcx + r10 + 0x24c]
     ec7:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x2cc], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     ed2:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x34c], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     edd:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0xcc], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     ee8:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x3cc], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     ef3:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x14c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     efe:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     f04:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
     f0a:      	vinsertps	xmm3, xmm7, dword ptr [rcx + r10 + 0x1cc], 0x30 # xmm3 = xmm7[0,1,2],mem[0]
     f15:      	vinsertf128	ymm4, ymm5, xmm6, 0x1
     f1b:      	vinsertf128	ymm7, ymm3, xmm8, 0x1
     f21:      	vmulps	ymm3, ymm1, ymm1
     f25:      	vmulps	ymm5, ymm2, ymm2
     f29:      	vaddps	ymm3, ymm3, ymm5
     f2d:      	vmulps	ymm5, ymm4, ymm4
     f31:      	vaddps	ymm3, ymm3, ymm5
     f35:      	vmulps	ymm5, ymm7, ymm7
     f39:      	vxorps	ymm1, ymm1, ymm0
     f3d:      	vaddps	ymm8, ymm3, ymm5
     f41:      	vdivps	ymm3, ymm1, ymm8
     f46:      	vxorps	ymm1, ymm2, ymm0
     f4a:      	vdivps	ymm5, ymm1, ymm8
     f4f:      	vxorps	ymm1, ymm4, ymm0
     f53:      	vdivps	ymm6, ymm1, ymm8
     f58:      	vdivps	ymm4, ymm7, ymm8
     f5d:      	vmovss	dword ptr [rdx + r10 + 0x40], xmm3
     f64:      	vextractf128	xmm1, ymm3, 0x1
     f6a:      	vmovss	dword ptr [rdx + r10 + 0x240], xmm1
     f74:      	vmovss	dword ptr [rdx + r10 + 0x44], xmm5
     f7b:      	vextractf128	xmm2, ymm5, 0x1
     f81:      	vmovss	dword ptr [rdx + r10 + 0x244], xmm2
     f8b:      	vextractf128	xmm7, ymm6, 0x1
     f91:      	vmovss	dword ptr [rdx + r10 + 0x48], xmm6
     f98:      	vmovss	dword ptr [rdx + r10 + 0x248], xmm7
     fa2:      	vmovss	dword ptr [rdx + r10 + 0x4c], xmm4
     fa9:      	vinsertps	xmm8, xmm5, xmm3, 0x4c # xmm8 = xmm3[1],xmm5[1],zero,zero
     faf:      	vshufps	xmm8, xmm8, xmm6, 0xd4  # xmm8 = xmm8[0,1],xmm6[1,3]
     fb4:      	vinsertps	xmm8, xmm8, xmm4, 0x70 # xmm8 = xmm8[0,1,2],xmm4[1]
     fba:      	vunpckhps	xmm9, xmm3, xmm5 # xmm9 = xmm3[2],xmm5[2],xmm3[3],xmm5[3]
     fbe:      	vblendps	xmm9, xmm6, xmm9, 0x3   # xmm9 = xmm9[0,1],xmm6[2,3]
     fc4:      	vmovups	xmmword ptr [rdx + r10 + 0xc0], xmm8
     fce:      	vinsertps	xmm8, xmm9, xmm4, 0xb0 # xmm8 = xmm9[0,1,2],xmm4[2]
     fd4:      	vshufps	xmm3, xmm5, xmm3, 0x33  # xmm3 = xmm5[3,0],xmm3[3,0]
     fd9:      	vshufps	xmm3, xmm3, xmm6, 0xf2  # xmm3 = xmm3[2,0],xmm6[3,3]
     fde:      	vmovups	xmmword ptr [rdx + r10 + 0x140], xmm8
     fe8:      	vblendps	xmm3, xmm3, xmm4, 0x8   # xmm3 = xmm3[0,1,2],xmm4[3]
     fee:      	vmovups	xmmword ptr [rdx + r10 + 0x1c0], xmm3
     ff8:      	vextractf128	xmm3, ymm4, 0x1
     ffe:      	vmovss	dword ptr [rdx + r10 + 0x24c], xmm3
    1008:      	vinsertps	xmm4, xmm2, xmm1, 0x4c # xmm4 = xmm1[1],xmm2[1],zero,zero
    100e:      	vshufps	xmm4, xmm4, xmm7, 0xd4  # xmm4 = xmm4[0,1],xmm7[1,3]
    1013:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
    1019:      	vmovups	xmmword ptr [rdx + r10 + 0x2c0], xmm4
    1023:      	vunpckhps	xmm4, xmm1, xmm2 # xmm4 = xmm1[2],xmm2[2],xmm1[3],xmm2[3]
    1027:      	vblendps	xmm4, xmm7, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm7[2,3]
    102d:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
    1033:      	vmovups	xmmword ptr [rdx + r10 + 0x340], xmm4
    103d:      	vshufps	xmm1, xmm2, xmm1, 0x33  # xmm1 = xmm2[3,0],xmm1[3,0]
    1042:      	vshufps	xmm1, xmm1, xmm7, 0xf2  # xmm1 = xmm1[2,0],xmm7[3,3]
    1047:      	vblendps	xmm1, xmm1, xmm3, 0x8   # xmm1 = xmm1[0,1,2],xmm3[3]
    104d:      	vmovups	xmmword ptr [rdx + r10 + 0x3c0], xmm1
    1057:      	vmovss	xmm1, dword ptr [rcx + r10 + 0x250]
    1061:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x2d0], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    106c:      	vmovss	xmm2, dword ptr [rcx + r10 + 0x50]
    1073:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0xd0], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    107e:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x350], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1089:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x54]
    1090:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x254]
    109a:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x150], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    10a5:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x2d4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    10b0:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x3d0], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    10bb:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x354], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    10c6:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x1d0], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    10d1:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0xd4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    10dc:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x3d4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    10e7:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x154], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    10f2:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x1d4], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    10fd:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x58]
    1104:      	vmovss	xmm6, dword ptr [rcx + r10 + 0x258]
    110e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x2d8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    1119:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0xd8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1124:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x358], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    112f:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x158], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    113a:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x3d8], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    1145:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x5c]
    114c:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x1d8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    1157:      	vmovss	xmm8, dword ptr [rcx + r10 + 0x25c]
    1161:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x2dc], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    116c:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x35c], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1177:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0xdc], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1182:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x3dc], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    118d:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x15c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1198:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
    119e:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
    11a4:      	vinsertps	xmm3, xmm7, dword ptr [rcx + r10 + 0x1dc], 0x30 # xmm3 = xmm7[0,1,2],mem[0]
    11af:      	vinsertf128	ymm4, ymm5, xmm6, 0x1
    11b5:      	vinsertf128	ymm7, ymm3, xmm8, 0x1
    11bb:      	vmulps	ymm3, ymm1, ymm1
    11bf:      	vmulps	ymm5, ymm2, ymm2
    11c3:      	vaddps	ymm3, ymm3, ymm5
    11c7:      	vmulps	ymm5, ymm4, ymm4
    11cb:      	vaddps	ymm3, ymm3, ymm5
    11cf:      	vmulps	ymm5, ymm7, ymm7
    11d3:      	vxorps	ymm1, ymm1, ymm0
    11d7:      	vaddps	ymm8, ymm3, ymm5
    11db:      	vdivps	ymm3, ymm1, ymm8
    11e0:      	vxorps	ymm1, ymm2, ymm0
    11e4:      	vdivps	ymm5, ymm1, ymm8
    11e9:      	vxorps	ymm1, ymm4, ymm0
    11ed:      	vdivps	ymm6, ymm1, ymm8
    11f2:      	vdivps	ymm4, ymm7, ymm8
    11f7:      	vmovss	dword ptr [rdx + r10 + 0x50], xmm3
    11fe:      	vextractf128	xmm1, ymm3, 0x1
    1204:      	vmovss	dword ptr [rdx + r10 + 0x250], xmm1
    120e:      	vmovss	dword ptr [rdx + r10 + 0x54], xmm5
    1215:      	vextractf128	xmm2, ymm5, 0x1
    121b:      	vmovss	dword ptr [rdx + r10 + 0x254], xmm2
    1225:      	vextractf128	xmm7, ymm6, 0x1
    122b:      	vmovss	dword ptr [rdx + r10 + 0x58], xmm6
    1232:      	vmovss	dword ptr [rdx + r10 + 0x258], xmm7
    123c:      	vmovss	dword ptr [rdx + r10 + 0x5c], xmm4
    1243:      	vinsertps	xmm8, xmm5, xmm3, 0x4c # xmm8 = xmm3[1],xmm5[1],zero,zero
    1249:      	vshufps	xmm8, xmm8, xmm6, 0xd4  # xmm8 = xmm8[0,1],xmm6[1,3]
    124e:      	vinsertps	xmm8, xmm8, xmm4, 0x70 # xmm8 = xmm8[0,1,2],xmm4[1]
    1254:      	vunpckhps	xmm9, xmm3, xmm5 # xmm9 = xmm3[2],xmm5[2],xmm3[3],xmm5[3]
    1258:      	vblendps	xmm9, xmm6, xmm9, 0x3   # xmm9 = xmm9[0,1],xmm6[2,3]
    125e:      	vmovups	xmmword ptr [rdx + r10 + 0xd0], xmm8
    1268:      	vinsertps	xmm8, xmm9, xmm4, 0xb0 # xmm8 = xmm9[0,1,2],xmm4[2]
    126e:      	vshufps	xmm3, xmm5, xmm3, 0x33  # xmm3 = xmm5[3,0],xmm3[3,0]
    1273:      	vshufps	xmm3, xmm3, xmm6, 0xf2  # xmm3 = xmm3[2,0],xmm6[3,3]
    1278:      	vmovups	xmmword ptr [rdx + r10 + 0x150], xmm8
    1282:      	vblendps	xmm3, xmm3, xmm4, 0x8   # xmm3 = xmm3[0,1,2],xmm4[3]
    1288:      	vmovups	xmmword ptr [rdx + r10 + 0x1d0], xmm3
    1292:      	vextractf128	xmm3, ymm4, 0x1
    1298:      	vmovss	dword ptr [rdx + r10 + 0x25c], xmm3
    12a2:      	vinsertps	xmm4, xmm2, xmm1, 0x4c # xmm4 = xmm1[1],xmm2[1],zero,zero
    12a8:      	vshufps	xmm4, xmm4, xmm7, 0xd4  # xmm4 = xmm4[0,1],xmm7[1,3]
    12ad:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
    12b3:      	vmovups	xmmword ptr [rdx + r10 + 0x2d0], xmm4
    12bd:      	vunpckhps	xmm4, xmm1, xmm2 # xmm4 = xmm1[2],xmm2[2],xmm1[3],xmm2[3]
    12c1:      	vblendps	xmm4, xmm7, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm7[2,3]
    12c7:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
    12cd:      	vmovups	xmmword ptr [rdx + r10 + 0x350], xmm4
    12d7:      	vshufps	xmm1, xmm2, xmm1, 0x33  # xmm1 = xmm2[3,0],xmm1[3,0]
    12dc:      	vshufps	xmm1, xmm1, xmm7, 0xf2  # xmm1 = xmm1[2,0],xmm7[3,3]
    12e1:      	vblendps	xmm1, xmm1, xmm3, 0x8   # xmm1 = xmm1[0,1,2],xmm3[3]
    12e7:      	vmovups	xmmword ptr [rdx + r10 + 0x3d0], xmm1
    12f1:      	vmovss	xmm1, dword ptr [rcx + r10 + 0x260]
    12fb:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x2e0], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1306:      	vmovss	xmm2, dword ptr [rcx + r10 + 0x60]
    130d:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0xe0], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    1318:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x360], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1323:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x64]
    132a:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x264]
    1334:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x160], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    133f:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x2e4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    134a:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x3e0], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1355:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x364], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1360:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x1e0], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    136b:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0xe4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    1376:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x3e4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    1381:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x164], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    138c:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x1e4], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1397:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x68]
    139e:      	vmovss	xmm6, dword ptr [rcx + r10 + 0x268]
    13a8:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x2e8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    13b3:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0xe8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    13be:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x368], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    13c9:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x168], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    13d4:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x3e8], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    13df:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x6c]
    13e6:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x1e8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    13f1:      	vmovss	xmm8, dword ptr [rcx + r10 + 0x26c]
    13fb:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x2ec], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1406:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x36c], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1411:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0xec], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    141c:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x3ec], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    1427:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x16c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1432:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
    1438:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
    143e:      	vinsertps	xmm3, xmm7, dword ptr [rcx + r10 + 0x1ec], 0x30 # xmm3 = xmm7[0,1,2],mem[0]
    1449:      	vinsertf128	ymm4, ymm5, xmm6, 0x1
    144f:      	vinsertf128	ymm7, ymm3, xmm8, 0x1
    1455:      	vmulps	ymm3, ymm1, ymm1
    1459:      	vmulps	ymm5, ymm2, ymm2
    145d:      	vaddps	ymm3, ymm3, ymm5
    1461:      	vmulps	ymm5, ymm4, ymm4
    1465:      	vaddps	ymm3, ymm3, ymm5
    1469:      	vmulps	ymm5, ymm7, ymm7
    146d:      	vxorps	ymm1, ymm1, ymm0
    1471:      	vaddps	ymm8, ymm3, ymm5
    1475:      	vdivps	ymm3, ymm1, ymm8
    147a:      	vxorps	ymm1, ymm2, ymm0
    147e:      	vdivps	ymm5, ymm1, ymm8
    1483:      	vxorps	ymm1, ymm4, ymm0
    1487:      	vdivps	ymm6, ymm1, ymm8
    148c:      	vdivps	ymm4, ymm7, ymm8
    1491:      	vmovss	dword ptr [rdx + r10 + 0x60], xmm3
    1498:      	vextractf128	xmm1, ymm3, 0x1
    149e:      	vmovss	dword ptr [rdx + r10 + 0x260], xmm1
    14a8:      	vmovss	dword ptr [rdx + r10 + 0x64], xmm5
    14af:      	vextractf128	xmm2, ymm5, 0x1
    14b5:      	vmovss	dword ptr [rdx + r10 + 0x264], xmm2
    14bf:      	vextractf128	xmm7, ymm6, 0x1
    14c5:      	vmovss	dword ptr [rdx + r10 + 0x68], xmm6
    14cc:      	vmovss	dword ptr [rdx + r10 + 0x268], xmm7
    14d6:      	vmovss	dword ptr [rdx + r10 + 0x6c], xmm4
    14dd:      	vinsertps	xmm8, xmm5, xmm3, 0x4c # xmm8 = xmm3[1],xmm5[1],zero,zero
    14e3:      	vshufps	xmm8, xmm8, xmm6, 0xd4  # xmm8 = xmm8[0,1],xmm6[1,3]
    14e8:      	vinsertps	xmm8, xmm8, xmm4, 0x70 # xmm8 = xmm8[0,1,2],xmm4[1]
    14ee:      	vunpckhps	xmm9, xmm3, xmm5 # xmm9 = xmm3[2],xmm5[2],xmm3[3],xmm5[3]
    14f2:      	vblendps	xmm9, xmm6, xmm9, 0x3   # xmm9 = xmm9[0,1],xmm6[2,3]
    14f8:      	vmovups	xmmword ptr [rdx + r10 + 0xe0], xmm8
    1502:      	vinsertps	xmm8, xmm9, xmm4, 0xb0 # xmm8 = xmm9[0,1,2],xmm4[2]
    1508:      	vshufps	xmm3, xmm5, xmm3, 0x33  # xmm3 = xmm5[3,0],xmm3[3,0]
    150d:      	vshufps	xmm3, xmm3, xmm6, 0xf2  # xmm3 = xmm3[2,0],xmm6[3,3]
    1512:      	vmovups	xmmword ptr [rdx + r10 + 0x160], xmm8
    151c:      	vblendps	xmm3, xmm3, xmm4, 0x8   # xmm3 = xmm3[0,1,2],xmm4[3]
    1522:      	vmovups	xmmword ptr [rdx + r10 + 0x1e0], xmm3
    152c:      	vextractf128	xmm3, ymm4, 0x1
    1532:      	vmovss	dword ptr [rdx + r10 + 0x26c], xmm3
    153c:      	vinsertps	xmm4, xmm2, xmm1, 0x4c # xmm4 = xmm1[1],xmm2[1],zero,zero
    1542:      	vshufps	xmm4, xmm4, xmm7, 0xd4  # xmm4 = xmm4[0,1],xmm7[1,3]
    1547:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
    154d:      	vmovups	xmmword ptr [rdx + r10 + 0x2e0], xmm4
    1557:      	vunpckhps	xmm4, xmm1, xmm2 # xmm4 = xmm1[2],xmm2[2],xmm1[3],xmm2[3]
    155b:      	vblendps	xmm4, xmm7, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm7[2,3]
    1561:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
    1567:      	vmovups	xmmword ptr [rdx + r10 + 0x360], xmm4
    1571:      	vshufps	xmm1, xmm2, xmm1, 0x33  # xmm1 = xmm2[3,0],xmm1[3,0]
    1576:      	vshufps	xmm1, xmm1, xmm7, 0xf2  # xmm1 = xmm1[2,0],xmm7[3,3]
    157b:      	vblendps	xmm1, xmm1, xmm3, 0x8   # xmm1 = xmm1[0,1,2],xmm3[3]
    1581:      	vmovups	xmmword ptr [rdx + r10 + 0x3e0], xmm1
    158b:      	vmovss	xmm1, dword ptr [rcx + r10 + 0x270]
    1595:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x2f0], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    15a0:      	vmovss	xmm2, dword ptr [rcx + r10 + 0x70]
    15a7:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0xf0], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    15b2:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x370], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    15bd:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x74]
    15c4:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x274]
    15ce:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x170], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    15d9:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x2f4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    15e4:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r10 + 0x3f0], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    15ef:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x374], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    15fa:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r10 + 0x1f0], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1605:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0xf4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    1610:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r10 + 0x3f4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    161b:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x174], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1626:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r10 + 0x1f4], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1631:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x78]
    1638:      	vmovss	xmm6, dword ptr [rcx + r10 + 0x278]
    1642:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x2f8], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    164d:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0xf8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1658:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x378], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1663:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x178], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    166e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r10 + 0x3f8], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    1679:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x7c]
    1680:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r10 + 0x1f8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    168b:      	vmovss	xmm8, dword ptr [rcx + r10 + 0x27c]
    1695:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x2fc], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    16a0:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x37c], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    16ab:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0xfc], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    16b6:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x3fc], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    16c1:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r10 + 0x17c], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    16cc:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
    16d2:      	vinsertf128	ymm2, ymm3, xmm4, 0x1
    16d8:      	vinsertps	xmm3, xmm7, dword ptr [rcx + r10 + 0x1fc], 0x30 # xmm3 = xmm7[0,1,2],mem[0]
    16e3:      	vinsertf128	ymm4, ymm5, xmm6, 0x1
    16e9:      	vinsertf128	ymm6, ymm3, xmm8, 0x1
    16ef:      	vmulps	ymm3, ymm1, ymm1
    16f3:      	vmulps	ymm5, ymm2, ymm2
    16f7:      	vaddps	ymm3, ymm3, ymm5
    16fb:      	vmulps	ymm5, ymm4, ymm4
    16ff:      	vaddps	ymm3, ymm3, ymm5
    1703:      	vmulps	ymm5, ymm6, ymm6
    1707:      	vxorps	ymm1, ymm1, ymm0
    170b:      	vaddps	ymm7, ymm3, ymm5
    170f:      	vdivps	ymm3, ymm1, ymm7
    1713:      	vxorps	ymm1, ymm2, ymm0
    1717:      	vdivps	ymm5, ymm1, ymm7
    171b:      	vxorps	ymm1, ymm4, ymm0
    171f:      	vdivps	ymm8, ymm1, ymm7
    1723:      	vdivps	ymm4, ymm6, ymm7
    1727:      	vmovss	dword ptr [rdx + r10 + 0x70], xmm3
    172e:      	vextractf128	xmm1, ymm3, 0x1
    1734:      	vmovss	dword ptr [rdx + r10 + 0x270], xmm1
    173e:      	vmovss	dword ptr [rdx + r10 + 0x74], xmm5
    1745:      	vextractf128	xmm2, ymm5, 0x1
    174b:      	vmovss	dword ptr [rdx + r10 + 0x274], xmm2
    1755:      	vmovss	dword ptr [rdx + r10 + 0x78], xmm8
    175c:      	vextractf128	xmm6, ymm8, 0x1
    1762:      	vmovss	dword ptr [rdx + r10 + 0x278], xmm6
    176c:      	vmovss	dword ptr [rdx + r10 + 0x7c], xmm4
    1773:      	vinsertps	xmm7, xmm5, xmm3, 0x4c # xmm7 = xmm3[1],xmm5[1],zero,zero
    1779:      	vshufps	xmm7, xmm7, xmm8, 0xd4  # xmm7 = xmm7[0,1],xmm8[1,3]
    177f:      	vinsertps	xmm7, xmm7, xmm4, 0x70 # xmm7 = xmm7[0,1,2],xmm4[1]
    1785:      	vmovups	xmmword ptr [rdx + r10 + 0xf0], xmm7
    178f:      	vunpckhps	xmm7, xmm3, xmm5 # xmm7 = xmm3[2],xmm5[2],xmm3[3],xmm5[3]
    1793:      	vblendps	xmm7, xmm8, xmm7, 0x3   # xmm7 = xmm7[0,1],xmm8[2,3]
    1799:      	vinsertps	xmm7, xmm7, xmm4, 0xb0 # xmm7 = xmm7[0,1,2],xmm4[2]
    179f:      	vmovups	xmmword ptr [rdx + r10 + 0x170], xmm7
    17a9:      	vshufps	xmm3, xmm5, xmm3, 0x33  # xmm3 = xmm5[3,0],xmm3[3,0]
    17ae:      	vshufps	xmm3, xmm3, xmm8, 0xf2  # xmm3 = xmm3[2,0],xmm8[3,3]
    17b4:      	vblendps	xmm3, xmm3, xmm4, 0x8   # xmm3 = xmm3[0,1,2],xmm4[3]
    17ba:      	vmovups	xmmword ptr [rdx + r10 + 0x1f0], xmm3
    17c4:      	vextractf128	xmm3, ymm4, 0x1
    17ca:      	vinsertps	xmm4, xmm2, xmm1, 0x4c # xmm4 = xmm1[1],xmm2[1],zero,zero
    17d0:      	vshufps	xmm4, xmm4, xmm6, 0xd4  # xmm4 = xmm4[0,1],xmm6[1,3]
    17d5:      	vmovss	dword ptr [rdx + r10 + 0x27c], xmm3
    17df:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
    17e5:      	vunpckhps	xmm5, xmm1, xmm2 # xmm5 = xmm1[2],xmm2[2],xmm1[3],xmm2[3]
    17e9:      	vblendps	xmm5, xmm6, xmm5, 0x3   # xmm5 = xmm5[0,1],xmm6[2,3]
    17ef:      	vmovups	xmmword ptr [rdx + r10 + 0x2f0], xmm4
    17f9:      	vinsertps	xmm4, xmm5, xmm3, 0xb0 # xmm4 = xmm5[0,1,2],xmm3[2]
    17ff:      	vshufps	xmm1, xmm2, xmm1, 0x33  # xmm1 = xmm2[3,0],xmm1[3,0]
    1804:      	vshufps	xmm1, xmm1, xmm6, 0xf2  # xmm1 = xmm1[2,0],xmm6[3,3]
    1809:      	vmovups	xmmword ptr [rdx + r10 + 0x370], xmm4
    1813:      	vblendps	xmm1, xmm1, xmm3, 0x8   # xmm1 = xmm1[0,1,2],xmm3[3]
    1819:      	vmovups	xmmword ptr [rdx + r10 + 0x3f0], xmm1
    1823:      	add	r9, 0x8
    1827:      	cmp	r9, rax
    182a:      	jne	0x350 <mag_inverse_Quatf8_independent+0x350>
    1830:      	cmp	r8, rax
    1833:      	je	0x313 <mag_inverse_Quatf8_independent+0x313>
    1839:      	jmp	0x50 <mag_inverse_Quatf8_independent+0x50>

0000000000000000 <dex_ctor_vec4_Quatf4_independent>:
       0:      	sub	rsp, 0x48
       4:      	test	r8, r8
       7:      	je	0x6f <dex_ctor_vec4_Quatf4_independent+0x6f>
       9:      	lea	rax, [rsp + 0x10]
       e:      	add	rcx, 0x30
      12:      	xor	r9d, r9d
      15:      	nop	word ptr cs:[rax + rax]
      20:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x30]
      27:      	vmovaps	xmmword ptr [rsp], xmm0
      2c:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x20]
      33:      	vmovaps	xmmword ptr [rax], xmm0
      37:      	vmovaps	xmm0, xmmword ptr [rcx + r9 - 0x10]
      3e:      	vmovaps	xmmword ptr [rax + 0x10], xmm0
      43:      	vmovaps	xmm0, xmmword ptr [rcx + r9]
      49:      	vmovaps	xmmword ptr [rax + 0x20], xmm0
      4e:      	vmovups	ymm0, ymmword ptr [rsp]
      53:      	vmovups	ymm1, ymmword ptr [rsp + 0x20]
      59:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm1
      60:      	vmovups	ymmword ptr [rdx + r9], ymm0
      66:      	add	r9, 0x40
      6a:      	dec	r8
      6d:      	jne	0x20 <dex_ctor_vec4_Quatf4_independent+0x20>
      6f:      	add	rsp, 0x48
      73:      	vzeroupper
      76:      	ret

0000000000000000 <mag_ctor_vec4_Quatf4_independent>:
       0:      	test	r8, r8
       3:      	je	0xe3 <mag_ctor_vec4_Quatf4_independent+0xe3>
       9:      	cmp	r8, 0x1
       d:      	jne	0x16 <mag_ctor_vec4_Quatf4_independent+0x16>
       f:      	xor	eax, eax
      11:      	jmp	0xab <mag_ctor_vec4_Quatf4_independent+0xab>
      16:      	mov	r9, r8
      19:      	and	r9, -0x2
      1d:      	mov	r10d, 0x70
      23:      	xor	eax, eax
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x70]
      37:      	vmovups	xmmword ptr [rdx + r10 - 0x70], xmm0
      3e:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x60]
      45:      	vmovups	xmmword ptr [rdx + r10 - 0x60], xmm0
      4c:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x50]
      53:      	vmovups	xmmword ptr [rdx + r10 - 0x50], xmm0
      5a:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x40]
      61:      	vmovups	xmmword ptr [rdx + r10 - 0x40], xmm0
      68:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x30]
      6f:      	vmovups	xmmword ptr [rdx + r10 - 0x30], xmm0
      76:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x20]
      7d:      	vmovups	xmmword ptr [rdx + r10 - 0x20], xmm0
      84:      	vmovups	xmm0, xmmword ptr [rcx + r10 - 0x10]
      8b:      	vmovups	xmmword ptr [rdx + r10 - 0x10], xmm0
      92:      	vmovups	xmm0, xmmword ptr [rcx + r10]
      98:      	vmovups	xmmword ptr [rdx + r10], xmm0
      9e:      	add	rax, 0x2
      a2:      	sub	r10, -0x80
      a6:      	cmp	r9, rax
      a9:      	jne	0x30 <mag_ctor_vec4_Quatf4_independent+0x30>
      ab:      	test	r8b, 0x1
      af:      	je	0xe3 <mag_ctor_vec4_Quatf4_independent+0xe3>
      b1:      	shl	rax, 0x6
      b5:      	vmovups	xmm0, xmmword ptr [rcx + rax]
      ba:      	vmovups	xmmword ptr [rdx + rax], xmm0
      bf:      	vmovups	xmm0, xmmword ptr [rcx + rax + 0x10]
      c5:      	vmovups	xmmword ptr [rdx + rax + 0x10], xmm0
      cb:      	vmovups	xmm0, xmmword ptr [rcx + rax + 0x20]
      d1:      	vmovups	xmmword ptr [rdx + rax + 0x20], xmm0
      d7:      	vmovups	xmm0, xmmword ptr [rcx + rax + 0x30]
      dd:      	vmovups	xmmword ptr [rdx + rax + 0x30], xmm0
      e3:      	ret

0000000000000000 <dex_normalizedx_Quatd2_independent>:
       0:      	sub	rsp, 0x48
       4:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
       a:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      10:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      16:      	vmovapd	xmmword ptr [rsp], xmm6
      1b:      	test	r8, r8
      1e:      	je	0xb3 <dex_normalizedx_Quatd2_independent+0xb3>
      24:      	mov	eax, 0x30
      29:      	vxorpd	xmm0, xmm0, xmm0
      2d:      	vmovddup	xmm1, qword ptr [rip]   # xmm1 = mem[0,0]
                                                # 0x35 <dex_normalizedx_Quatd2_independent+0x35>
		0000000000000031:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      35:      	nop	word ptr cs:[rax + rax]
      40:      	vmovapd	xmm2, xmmword ptr [rcx + rax - 0x30]
      46:      	vmovapd	xmm3, xmmword ptr [rcx + rax - 0x20]
      4c:      	vmovapd	xmm4, xmmword ptr [rcx + rax - 0x10]
      52:      	vmovapd	xmm5, xmmword ptr [rcx + rax]
      57:      	vmulpd	xmm6, xmm5, xmm5
      5b:      	vmulpd	xmm7, xmm4, xmm4
      5f:      	vmulpd	xmm8, xmm3, xmm3
      63:      	vmulpd	xmm9, xmm2, xmm2
      67:      	vaddpd	xmm8, xmm9, xmm8
      6c:      	vaddpd	xmm7, xmm8, xmm7
      70:      	vaddpd	xmm6, xmm7, xmm6
      74:      	vsqrtpd	xmm7, xmm6
      78:      	vcmpeqpd	xmm6, xmm6, xmm0
      7d:      	vblendvpd	xmm6, xmm7, xmm1, xmm6
      83:      	vdivpd	xmm2, xmm2, xmm6
      87:      	vdivpd	xmm3, xmm3, xmm6
      8b:      	vdivpd	xmm4, xmm4, xmm6
      8f:      	vdivpd	xmm5, xmm5, xmm6
      93:      	vmovapd	xmmword ptr [rdx + rax - 0x30], xmm2
      99:      	vmovapd	xmmword ptr [rdx + rax - 0x20], xmm3
      9f:      	vmovapd	xmmword ptr [rdx + rax - 0x10], xmm4
      a5:      	vmovapd	xmmword ptr [rdx + rax], xmm5
      aa:      	add	rax, 0x40
      ae:      	dec	r8
      b1:      	jne	0x40 <dex_normalizedx_Quatd2_independent+0x40>
      b3:      	vmovaps	xmm6, xmmword ptr [rsp]
      b8:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      be:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      c4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      ca:      	add	rsp, 0x48
      ce:      	ret

0000000000000000 <mag_normalizedx_Quatd2_independent>:
       0:      	sub	rsp, 0x58
       4:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
       a:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      10:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      16:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      1c:      	vmovapd	xmmword ptr [rsp], xmm6
      21:      	test	r8, r8
      24:      	je	0xe9 <mag_normalizedx_Quatd2_independent+0xe9>
      2a:      	cmp	r8, 0x1
      2e:      	je	0x54 <mag_normalizedx_Quatd2_independent+0x54>
      30:      	mov	rax, r8
      33:      	shl	rax, 0x6
      37:      	lea	r9, [rdx + rax]
      3b:      	add	rax, rcx
      3e:      	cmp	rdx, rax
      41:      	setb	al
      44:      	cmp	rcx, r9
      47:      	setb	r9b
      4b:      	test	al, r9b
      4e:      	je	0x10e <mag_normalizedx_Quatd2_independent+0x10e>
      54:      	xor	eax, eax
      56:      	sub	r8, rax
      59:      	shl	rax, 0x6
      5d:      	or	rax, 0x20
      61:      	nop	word ptr cs:[rax + rax]
      70:      	vmovupd	ymm0, ymmword ptr [rcx + rax - 0x20]
      76:      	vmulpd	ymm1, ymm0, ymm0
      7a:      	vextractf128	xmm2, ymm1, 0x1
      80:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      85:      	vaddsd	xmm1, xmm1, xmm3
      89:      	vaddsd	xmm1, xmm1, xmm2
      8d:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      92:      	vaddsd	xmm1, xmm1, xmm2
      96:      	vsqrtsd	xmm1, xmm1, xmm1
      9a:      	vbroadcastsd	ymm1, xmm1
      9f:      	vdivpd	ymm0, ymm0, ymm1
      a3:      	vmovupd	ymmword ptr [rdx + rax - 0x20], ymm0
      a9:      	vmovupd	ymm0, ymmword ptr [rcx + rax]
      ae:      	vmulpd	ymm1, ymm0, ymm0
      b2:      	vextractf128	xmm2, ymm1, 0x1
      b8:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      bd:      	vaddsd	xmm1, xmm1, xmm3
      c1:      	vaddsd	xmm1, xmm1, xmm2
      c5:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
      ca:      	vaddsd	xmm1, xmm1, xmm2
      ce:      	vsqrtsd	xmm1, xmm1, xmm1
      d2:      	vbroadcastsd	ymm1, xmm1
      d7:      	vdivpd	ymm0, ymm0, ymm1
      db:      	vmovupd	ymmword ptr [rdx + rax], ymm0
      e0:      	add	rax, 0x40
      e4:      	dec	r8
      e7:      	jne	0x70 <mag_normalizedx_Quatd2_independent+0x70>
      e9:      	vmovaps	xmm6, xmmword ptr [rsp]
      ee:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      f4:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      fa:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     100:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     106:      	add	rsp, 0x58
     10a:      	vzeroupper
     10d:      	ret
     10e:      	mov	rax, r8
     111:      	and	rax, -0x2
     115:      	xor	r9d, r9d
     118:      	mov	r10, rax
     11b:      	nop	dword ptr [rax + rax]
     120:      	vmovsd	xmm0, qword ptr [rcx + r9]
     126:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x8]
     12d:      	vmovsd	xmm2, qword ptr [rcx + r9 + 0x10]
     134:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x18]
     13b:      	vmovhpd	xmm4, xmm0, qword ptr [rcx + r9 + 0x40] # xmm4 = xmm0[0],mem[0]
     142:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + r9 + 0x48] # xmm1 = xmm1[0],mem[0]
     149:      	vmovhpd	xmm0, xmm2, qword ptr [rcx + r9 + 0x50] # xmm0 = xmm2[0],mem[0]
     150:      	vmulpd	xmm2, xmm4, xmm4
     154:      	vmulpd	xmm5, xmm1, xmm1
     158:      	vaddpd	xmm2, xmm2, xmm5
     15c:      	vmulpd	xmm5, xmm0, xmm0
     160:      	vaddpd	xmm2, xmm2, xmm5
     164:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0x58] # xmm3 = xmm3[0],mem[0]
     16b:      	vmulpd	xmm5, xmm3, xmm3
     16f:      	vaddpd	xmm2, xmm2, xmm5
     173:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x20]
     17a:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + r9 + 0x60] # xmm5 = xmm5[0],mem[0]
     181:      	vsqrtpd	xmm2, xmm2
     185:      	vmovsd	xmm6, qword ptr [rcx + r9 + 0x28]
     18c:      	vmovhpd	xmm6, xmm6, qword ptr [rcx + r9 + 0x68] # xmm6 = xmm6[0],mem[0]
     193:      	vmovsd	xmm7, qword ptr [rcx + r9 + 0x30]
     19a:      	vmovhpd	xmm7, xmm7, qword ptr [rcx + r9 + 0x70] # xmm7 = xmm7[0],mem[0]
     1a1:      	vmulpd	xmm8, xmm5, xmm5
     1a5:      	vmulpd	xmm9, xmm6, xmm6
     1a9:      	vaddpd	xmm8, xmm8, xmm9
     1ae:      	vmulpd	xmm9, xmm7, xmm7
     1b2:      	vaddpd	xmm8, xmm8, xmm9
     1b7:      	vmovsd	xmm9, qword ptr [rcx + r9 + 0x38]
     1be:      	vmovhpd	xmm9, xmm9, qword ptr [rcx + r9 + 0x78] # xmm9 = xmm9[0],mem[0]
     1c5:      	vmulpd	xmm10, xmm9, xmm9
     1ca:      	vaddpd	xmm8, xmm8, xmm10
     1cf:      	vsqrtpd	xmm8, xmm8
     1d4:      	vinsertf128	ymm1, ymm4, xmm1, 0x1
     1da:      	vinsertf128	ymm2, ymm2, xmm2, 0x1
     1e0:      	vdivpd	ymm1, ymm1, ymm2
     1e4:      	vinsertf128	ymm0, ymm0, xmm3, 0x1
     1ea:      	vdivpd	ymm0, ymm0, ymm2
     1ee:      	vinsertf128	ymm2, ymm5, xmm6, 0x1
     1f4:      	vinsertf128	ymm3, ymm8, xmm8, 0x1
     1fa:      	vdivpd	ymm2, ymm2, ymm3
     1fe:      	vinsertf128	ymm4, ymm7, xmm9, 0x1
     204:      	vdivpd	ymm3, ymm4, ymm3
     208:      	vperm2f128	ymm4, ymm1, ymm0, 0x31 # ymm4 = ymm1[2,3],ymm0[2,3]
     20e:      	vinsertf128	ymm0, ymm1, xmm0, 0x1
     214:      	vunpcklpd	ymm1, ymm0, ymm4 # ymm1 = ymm0[0],ymm4[0],ymm0[2],ymm4[2]
     218:      	vperm2f128	ymm5, ymm2, ymm3, 0x31 # ymm5 = ymm2[2,3],ymm3[2,3]
     21e:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     224:      	vunpcklpd	ymm3, ymm2, ymm5 # ymm3 = ymm2[0],ymm5[0],ymm2[2],ymm5[2]
     228:      	vunpckhpd	ymm0, ymm0, ymm4 # ymm0 = ymm0[1],ymm4[1],ymm0[3],ymm4[3]
     22c:      	vunpckhpd	ymm2, ymm2, ymm5 # ymm2 = ymm2[1],ymm5[1],ymm2[3],ymm5[3]
     230:      	vmovupd	ymmword ptr [rdx + r9 + 0x60], ymm2
     237:      	vmovupd	ymmword ptr [rdx + r9 + 0x40], ymm0
     23e:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm3
     245:      	vmovupd	ymmword ptr [rdx + r9], ymm1
     24b:      	sub	r9, -0x80
     24f:      	add	r10, -0x2
     253:      	jne	0x120 <mag_normalizedx_Quatd2_independent+0x120>
     259:      	cmp	r8, rax
     25c:      	je	0xe9 <mag_normalizedx_Quatd2_independent+0xe9>
     262:      	jmp	0x56 <mag_normalizedx_Quatd2_independent+0x56>

0000000000000000 <dex_rotateSSE2_Quatf16_independent>:
       0:      	sub	rsp, 0x188
       7:      	vmovaps	xmmword ptr [rsp + 0x170], xmm15
      10:      	vmovaps	xmmword ptr [rsp + 0x160], xmm14
      19:      	vmovaps	xmmword ptr [rsp + 0x150], xmm13
      22:      	vmovaps	xmmword ptr [rsp + 0x140], xmm12
      2b:      	vmovaps	xmmword ptr [rsp + 0x130], xmm11
      34:      	vmovaps	xmmword ptr [rsp + 0x120], xmm10
      3d:      	vmovaps	xmmword ptr [rsp + 0x110], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0x100], xmm8
      4f:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm7
      58:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm6
      61:      	test	r8, r8
      64:      	je	0x289 <dex_rotateSSE2_Quatf16_independent+0x289>
      6a:      	add	rcx, 0x1e0
      71:      	add	rdx, 0xa0
      78:      	nop	dword ptr [rax + rax]
      80:      	vmovaps	ymm2, ymmword ptr [rcx - 0x60]
      85:      	vmovaps	ymm5, ymmword ptr [rcx - 0x40]
      8a:      	vmovaps	ymm1, ymmword ptr [rcx - 0xa0]
      92:      	vmovaps	ymm3, ymmword ptr [rcx - 0x80]
      97:      	vmovaps	ymm0, ymmword ptr [rcx - 0xe0]
      9f:      	vmovups	ymmword ptr [rsp + 0xc0], ymm0
      a8:      	vmovaps	ymm4, ymmword ptr [rcx - 0xc0]
      b0:      	vmovaps	ymm10, ymmword ptr [rcx - 0x1e0]
      b8:      	vmovaps	ymm12, ymmword ptr [rcx - 0x1c0]
      c0:      	vmovaps	ymm8, ymmword ptr [rcx - 0x1a0]
      c8:      	vmovaps	ymm11, ymmword ptr [rcx - 0x180]
      d0:      	vmovaps	ymm6, ymmword ptr [rcx - 0x160]
      d8:      	vmovaps	ymm9, ymmword ptr [rcx - 0x140]
      e0:      	vmulps	ymm7, ymm11, ymm5
      e4:      	vmulps	ymm13, ymm8, ymm2
      e8:      	vmulps	ymm14, ymm9, ymm3
      ec:      	vsubps	ymm7, ymm14, ymm7
      f0:      	vmulps	ymm14, ymm1, ymm6
      f4:      	vsubps	ymm13, ymm14, ymm13
      f9:      	vmovups	ymmword ptr [rsp + 0x20], ymm13
      ff:      	vmulps	ymm14, ymm9, ymm4
     103:      	vmulps	ymm15, ymm12, ymm5
     107:      	vsubps	ymm13, ymm15, ymm14
     10c:      	vmovups	ymmword ptr [rsp], ymm13
     111:      	vmulps	ymm15, ymm0, ymm6
     115:      	vmulps	ymm13, ymm10, ymm2
     119:      	vsubps	ymm13, ymm13, ymm15
     11e:      	vmovups	ymmword ptr [rsp + 0xa0], ymm13
     127:      	vmulps	ymm15, ymm12, ymm3
     12b:      	vmulps	ymm13, ymm11, ymm4
     12f:      	vsubps	ymm13, ymm13, ymm15
     134:      	vmovups	ymmword ptr [rsp + 0x80], ymm13
     13d:      	vmulps	ymm15, ymm10, ymm1
     141:      	vmulps	ymm14, ymm8, ymm0
     145:      	vsubps	ymm0, ymm14, ymm15
     14a:      	vmovups	ymmword ptr [rsp + 0x60], ymm0
     150:      	vaddps	ymm7, ymm7, ymm7
     154:      	vmovaps	ymm15, ymmword ptr [rcx]
     158:      	vmulps	ymm13, ymm15, ymm7
     15c:      	vaddps	ymm13, ymm12, ymm13
     161:      	vmovups	ymm0, ymmword ptr [rsp + 0x20]
     167:      	vaddps	ymm12, ymm0, ymm0
     16b:      	vmovaps	ymm0, ymmword ptr [rcx - 0x20]
     170:      	vmulps	ymm14, ymm12, ymm0
     174:      	vaddps	ymm10, ymm10, ymm14
     179:      	vmovups	ymmword ptr [rsp + 0x40], ymm10
     17f:      	vmovups	ymm10, ymmword ptr [rsp]
     184:      	vaddps	ymm14, ymm10, ymm10
     189:      	vmulps	ymm10, ymm15, ymm14
     18e:      	vaddps	ymm10, ymm11, ymm10
     193:      	vmovups	ymmword ptr [rsp], ymm10
     198:      	vmovups	ymm10, ymmword ptr [rsp + 0xa0]
     1a1:      	vaddps	ymm11, ymm10, ymm10
     1a6:      	vmulps	ymm10, ymm11, ymm0
     1aa:      	vaddps	ymm8, ymm8, ymm10
     1af:      	vmovups	ymm10, ymmword ptr [rsp + 0x80]
     1b8:      	vaddps	ymm10, ymm10, ymm10
     1bd:      	vmulps	ymm15, ymm10, ymm15
     1c2:      	vaddps	ymm9, ymm9, ymm15
     1c7:      	vmovups	ymm15, ymmword ptr [rsp + 0x60]
     1cd:      	vaddps	ymm15, ymm15, ymm15
     1d2:      	vmulps	ymm0, ymm15, ymm0
     1d6:      	vaddps	ymm0, ymm6, ymm0
     1da:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
     1e0:      	vmulps	ymm6, ymm14, ymm5
     1e4:      	vmulps	ymm0, ymm10, ymm3
     1e8:      	vsubps	ymm0, ymm0, ymm6
     1ec:      	vaddps	ymm0, ymm13, ymm0
     1f0:      	vmulps	ymm6, ymm11, ymm2
     1f4:      	vmulps	ymm13, ymm15, ymm1
     1f8:      	vsubps	ymm6, ymm13, ymm6
     1fc:      	vaddps	ymm6, ymm6, ymmword ptr [rsp + 0x40]
     202:      	vmulps	ymm10, ymm10, ymm4
     206:      	vmulps	ymm5, ymm5, ymm7
     20a:      	vsubps	ymm5, ymm5, ymm10
     20f:      	vaddps	ymm5, ymm5, ymmword ptr [rsp]
     214:      	vmovups	ymm13, ymmword ptr [rsp + 0xc0]
     21d:      	vmulps	ymm10, ymm13, ymm15
     222:      	vmulps	ymm2, ymm12, ymm2
     226:      	vsubps	ymm2, ymm2, ymm10
     22b:      	vaddps	ymm2, ymm8, ymm2
     22f:      	vmulps	ymm3, ymm3, ymm7
     233:      	vmulps	ymm1, ymm12, ymm1
     237:      	vmulps	ymm4, ymm14, ymm4
     23b:      	vsubps	ymm3, ymm4, ymm3
     23f:      	vaddps	ymm3, ymm9, ymm3
     243:      	vmulps	ymm4, ymm13, ymm11
     248:      	vsubps	ymm1, ymm4, ymm1
     24c:      	vaddps	ymm1, ymm1, ymmword ptr [rsp + 0x20]
     252:      	vmovaps	ymmword ptr [rdx - 0xa0], ymm6
     25a:      	vmovaps	ymmword ptr [rdx - 0x80], ymm0
     25f:      	vmovaps	ymmword ptr [rdx - 0x60], ymm2
     264:      	vmovaps	ymmword ptr [rdx - 0x40], ymm5
     269:      	vmovaps	ymmword ptr [rdx - 0x20], ymm1
     26e:      	vmovaps	ymmword ptr [rdx], ymm3
     272:      	add	rcx, 0x200
     279:      	add	rdx, 0xc0
     280:      	dec	r8
     283:      	jne	0x80 <dex_rotateSSE2_Quatf16_independent+0x80>
     289:      	vmovaps	xmm6, xmmword ptr [rsp + 0xe0]
     292:      	vmovaps	xmm7, xmmword ptr [rsp + 0xf0]
     29b:      	vmovaps	xmm8, xmmword ptr [rsp + 0x100]
     2a4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x110]
     2ad:      	vmovaps	xmm10, xmmword ptr [rsp + 0x120]
     2b6:      	vmovaps	xmm11, xmmword ptr [rsp + 0x130]
     2bf:      	vmovaps	xmm12, xmmword ptr [rsp + 0x140]
     2c8:      	vmovaps	xmm13, xmmword ptr [rsp + 0x150]
     2d1:      	vmovaps	xmm14, xmmword ptr [rsp + 0x160]
     2da:      	vmovaps	xmm15, xmmword ptr [rsp + 0x170]
     2e3:      	add	rsp, 0x188
     2ea:      	vzeroupper
     2ed:      	ret

0000000000000000 <mag_rotateSSE2_Quatf16_independent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0xe0
       a:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm15
      13:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm14
      1c:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm13
      25:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm12
      2e:      	vmovaps	xmmword ptr [rsp + 0x90], xmm11
      37:      	vmovaps	xmmword ptr [rsp + 0x80], xmm10
      40:      	vmovaps	xmmword ptr [rsp + 0x70], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0x60], xmm8
      4c:      	vmovaps	xmmword ptr [rsp + 0x50], xmm7
      52:      	vmovaps	xmmword ptr [rsp + 0x40], xmm6
      58:      	test	r8, r8
      5b:      	je	0x44c <mag_rotateSSE2_Quatf16_independent+0x44c>
      61:      	lea	rax, [r8 + 2*r8]
      65:      	shl	rax, 0x6
      69:      	add	rax, rdx
      6c:      	mov	r9, r8
      6f:      	shl	r9, 0x9
      73:      	add	r9, rcx
      76:      	cmp	rdx, r9
      79:      	setb	r9b
      7d:      	cmp	rcx, rax
      80:      	setb	al
      83:      	and	al, r9b
      86:      	lea	r9, [rdx + 0x8]
      8a:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x93 <mag_rotateSSE2_Quatf16_independent+0x93>
		000000000000008f:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
      93:      	vmovups	ymmword ptr [rsp + 0x20], ymm0
      99:      	xor	r10d, r10d
      9c:      	vbroadcastsd	ymm0, qword ptr [rip] # 0xa5 <mag_rotateSSE2_Quatf16_independent+0xa5>
		00000000000000a1:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
      a5:      	vmovups	ymmword ptr [rsp], ymm0
      aa:      	mov	r11, rcx
      ad:      	nop	dword ptr [rax]
      b0:      	test	al, al
      b2:      	je	0xc0 <mag_rotateSSE2_Quatf16_independent+0xc0>
      b4:      	xor	edi, edi
      b6:      	jmp	0x34a <mag_rotateSSE2_Quatf16_independent+0x34a>
      bb:      	nop	dword ptr [rax + rax]
      c0:      	mov	rsi, r10
      c3:      	shl	rsi, 0x9
      c7:      	add	rsi, rcx
      ca:      	vmovups	ymm4, ymmword ptr [rsi + 0x20]
      cf:      	vmovups	ymm5, ymmword ptr [rsi + 0x40]
      d4:      	vmovups	ymm6, ymmword ptr [rsi + 0x60]
      d9:      	vmovups	ymm0, ymmword ptr [rsp + 0x20]
      df:      	vpermps	ymm2, ymm0, ymm6
      e4:      	vpermps	ymm3, ymm0, ymm5
      e9:      	vblendps	ymm2, ymm3, ymm2, 0xc0  # ymm2 = ymm3[0,1,2,3,4,5],ymm2[6,7]
      ef:      	vpermps	ymm3, ymm0, ymm4
      f4:      	vmovups	xmm8, xmmword ptr [rsi]
      f8:      	vmovups	xmm9, xmmword ptr [rsi + 0x10]
      fd:      	vmovups	xmm7, xmmword ptr [rsi + 0x20]
     102:      	vunpcklps	xmm10, xmm8, xmm9 # xmm10 = xmm8[0],xmm9[0],xmm8[1],xmm9[1]
     107:      	vblendps	xmm3, xmm3, xmm10, 0x3  # xmm3 = xmm10[0,1],xmm3[2,3]
     10d:      	vblendps	ymm2, ymm3, ymm2, 0xf0  # ymm2 = ymm3[0,1,2,3],ymm2[4,5,6,7]
     113:      	vmovups	ymm1, ymmword ptr [rsp]
     118:      	vpermps	ymm3, ymm1, ymm6
     11d:      	vpermps	ymm10, ymm1, ymm5
     122:      	vunpcklps	xmm7, xmm7, xmmword ptr [rsi + 0x30] # xmm7 = xmm7[0],mem[0],xmm7[1],mem[1]
     127:      	vpermps	ymm11, ymm1, ymmword ptr [rsi]
     12c:      	vblendps	ymm3, ymm10, ymm3, 0xc0 # ymm3 = ymm10[0,1,2,3,4,5],ymm3[6,7]
     132:      	vblendps	xmm10, xmm7, xmm11, 0x3 # xmm10 = xmm11[0,1],xmm7[2,3]
     138:      	vbroadcastsd	ymm7, qword ptr [rip] # 0x141 <mag_rotateSSE2_Quatf16_independent+0x141>
		000000000000013d:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     141:      	vblendps	ymm3, ymm10, ymm3, 0xf0 # ymm3 = ymm10[0,1,2,3],ymm3[4,5,6,7]
     147:      	vpermps	ymm6, ymm7, ymm6
     14c:      	vpermps	ymm5, ymm7, ymm5
     151:      	vblendps	ymm5, ymm5, ymm6, 0xc0  # ymm5 = ymm5[0,1,2,3,4,5],ymm6[6,7]
     157:      	vpermps	ymm4, ymm7, ymm4
     15c:      	vunpckhps	xmm6, xmm8, xmm9 # xmm6 = xmm8[2],xmm9[2],xmm8[3],xmm9[3]
     161:      	vblendps	xmm4, xmm4, xmm6, 0x3   # xmm4 = xmm6[0,1],xmm4[2,3]
     167:      	vblendps	ymm4, ymm4, ymm5, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm5[4,5,6,7]
     16d:      	vmovups	ymm8, ymmword ptr [rsi + 0x100]
     175:      	vmovups	ymm11, ymmword ptr [rsi + 0x120]
     17d:      	vmovups	ymm9, ymmword ptr [rsi + 0x140]
     185:      	vmovups	ymm10, ymmword ptr [rsi + 0x160]
     18d:      	vpermps	ymm5, ymm0, ymm10
     192:      	vpermps	ymm6, ymm0, ymm9
     197:      	vblendps	ymm5, ymm6, ymm5, 0xc0  # ymm5 = ymm6[0,1,2,3,4,5],ymm5[6,7]
     19d:      	vmovups	xmm12, xmmword ptr [rsi + 0x110]
     1a5:      	vmovups	xmm13, xmmword ptr [rsi + 0x100]
     1ad:      	vunpcklps	xmm6, xmm13, xmm12 # xmm6 = xmm13[0],xmm12[0],xmm13[1],xmm12[1]
     1b2:      	vpermps	ymm14, ymm0, ymm11
     1b7:      	vblendps	xmm6, xmm14, xmm6, 0x3  # xmm6 = xmm6[0,1],xmm14[2,3]
     1bd:      	vblendps	ymm5, ymm6, ymm5, 0xf0  # ymm5 = ymm6[0,1,2,3],ymm5[4,5,6,7]
     1c3:      	vpermps	ymm6, ymm1, ymm10
     1c8:      	vpermps	ymm14, ymm1, ymm9
     1cd:      	vblendps	ymm6, ymm14, ymm6, 0xc0 # ymm6 = ymm14[0,1,2,3,4,5],ymm6[6,7]
     1d3:      	vmovups	xmm14, xmmword ptr [rsi + 0x130]
     1db:      	vmovups	xmm15, xmmword ptr [rsi + 0x120]
     1e3:      	vunpcklps	xmm0, xmm15, xmm14 # xmm0 = xmm15[0],xmm14[0],xmm15[1],xmm14[1]
     1e8:      	vpermps	ymm1, ymm1, ymm8
     1ed:      	vblendps	xmm0, xmm0, xmm1, 0x3   # xmm0 = xmm1[0,1],xmm0[2,3]
     1f3:      	vblendps	ymm6, ymm0, ymm6, 0xf0  # ymm6 = ymm0[0,1,2,3],ymm6[4,5,6,7]
     1f9:      	vpermps	ymm0, ymm7, ymm10
     1fe:      	vpermps	ymm1, ymm7, ymm9
     203:      	vblendps	ymm0, ymm1, ymm0, 0xc0  # ymm0 = ymm1[0,1,2,3,4,5],ymm0[6,7]
     209:      	vunpckhps	xmm1, xmm13, xmm12 # xmm1 = xmm13[2],xmm12[2],xmm13[3],xmm12[3]
     20e:      	vpermps	ymm7, ymm7, ymm11
     213:      	vblendps	xmm1, xmm7, xmm1, 0x3   # xmm1 = xmm1[0,1],xmm7[2,3]
     219:      	vblendps	ymm7, ymm1, ymm0, 0xf0  # ymm7 = ymm1[0,1,2,3],ymm0[4,5,6,7]
     21f:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x228 <mag_rotateSSE2_Quatf16_independent+0x228>
		0000000000000224:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     228:      	vpermps	ymm1, ymm0, ymm10
     22d:      	vpermps	ymm9, ymm0, ymm9
     232:      	vblendps	ymm1, ymm9, ymm1, 0xc0  # ymm1 = ymm9[0,1,2,3,4,5],ymm1[6,7]
     238:      	vunpckhps	xmm9, xmm15, xmm14 # xmm9 = xmm15[2],xmm14[2],xmm15[3],xmm14[3]
     23d:      	vpermps	ymm0, ymm0, ymm8
     242:      	vblendps	xmm0, xmm9, xmm0, 0x3   # xmm0 = xmm0[0,1],xmm9[2,3]
     248:      	vblendps	ymm0, ymm0, ymm1, 0xf0  # ymm0 = ymm0[0,1,2,3],ymm1[4,5,6,7]
     24e:      	vmulps	ymm1, ymm4, ymm6
     252:      	vmulps	ymm8, ymm3, ymm7
     256:      	vsubps	ymm1, ymm1, ymm8
     25b:      	vmulps	ymm8, ymm2, ymm7
     25f:      	vmulps	ymm9, ymm4, ymm5
     263:      	vsubps	ymm8, ymm8, ymm9
     268:      	vmulps	ymm9, ymm3, ymm5
     26c:      	vmulps	ymm10, ymm2, ymm6
     270:      	vsubps	ymm9, ymm9, ymm10
     275:      	vaddps	ymm1, ymm1, ymm1
     279:      	vaddps	ymm8, ymm8, ymm8
     27e:      	vaddps	ymm9, ymm9, ymm9
     283:      	vmulps	ymm10, ymm0, ymm1
     287:      	vaddps	ymm2, ymm10, ymm2
     28b:      	vmulps	ymm10, ymm8, ymm0
     28f:      	vmulps	ymm0, ymm9, ymm0
     293:      	vaddps	ymm3, ymm10, ymm3
     297:      	vaddps	ymm0, ymm4, ymm0
     29b:      	vmulps	ymm4, ymm9, ymm6
     29f:      	vmulps	ymm10, ymm8, ymm7
     2a3:      	vsubps	ymm4, ymm4, ymm10
     2a8:      	vaddps	ymm2, ymm2, ymm4
     2ac:      	vmulps	ymm4, ymm7, ymm1
     2b0:      	vmulps	ymm7, ymm9, ymm5
     2b4:      	vsubps	ymm4, ymm4, ymm7
     2b8:      	vaddps	ymm3, ymm3, ymm4
     2bc:      	vmulps	ymm4, ymm8, ymm5
     2c0:      	vmulps	ymm1, ymm6, ymm1
     2c4:      	vsubps	ymm1, ymm4, ymm1
     2c8:      	vaddps	ymm0, ymm0, ymm1
     2cc:      	vpermpd	ymm1, ymm2, 0x60        # ymm1 = ymm2[0,0,2,1]
     2d2:      	vshufps	xmm4, xmm3, xmm3, 0xa1  # xmm4 = xmm3[1,0,2,2]
     2d7:      	vpermpd	ymm4, ymm4, 0x44        # ymm4 = ymm4[0,1,0,1]
     2dd:      	vblendps	ymm1, ymm1, ymm4, 0x92  # ymm1 = ymm1[0],ymm4[1],ymm1[2,3],ymm4[4],ymm1[5,6],ymm4[7]
     2e3:      	vbroadcastsd	ymm4, xmm0
     2e8:      	vblendps	ymm1, ymm1, ymm4, 0x24  # ymm1 = ymm1[0,1],ymm4[2],ymm1[3,4],ymm4[5],ymm1[6,7]
     2ee:      	vpermpd	ymm4, ymm2, 0xff        # ymm4 = ymm2[3,3,3,3]
     2f4:      	vshufps	ymm5, ymm3, ymm3, 0xf9  # ymm5 = ymm3[1,2,3,3,5,6,7,7]
     2f9:      	vpermpd	ymm5, ymm5, 0xea        # ymm5 = ymm5[2,2,2,3]
     2ff:      	vblendps	ymm4, ymm5, ymm4, 0x24  # ymm4 = ymm5[0,1],ymm4[2],ymm5[3,4],ymm4[5],ymm5[6,7]
     305:      	vpermpd	ymm5, ymm0, 0xf6        # ymm5 = ymm0[2,1,3,3]
     30b:      	vblendps	ymm4, ymm4, ymm5, 0x92  # ymm4 = ymm4[0],ymm5[1],ymm4[2,3],ymm5[4],ymm4[5,6],ymm5[7]
     311:      	vshufps	ymm3, ymm3, ymm3, 0xf0  # ymm3 = ymm3[0,0,3,3,4,4,7,7]
     316:      	vshufpd	ymm2, ymm2, ymm2, 0x1   # ymm2 = ymm2[1,0,2,2]
     31b:      	vblendps	ymm2, ymm2, ymm3, 0x24  # ymm2 = ymm2[0,1],ymm3[2],ymm2[3,4],ymm3[5],ymm2[6,7]
     321:      	vshufpd	ymm0, ymm0, ymm0, 0x3   # ymm0 = ymm0[1,1,2,2]
     326:      	vblendps	ymm0, ymm2, ymm0, 0x49  # ymm0 = ymm0[0],ymm2[1,2],ymm0[3],ymm2[4,5],ymm0[6],ymm2[7]
     32c:      	lea	rsi, [r10 + 2*r10]
     330:      	shl	rsi, 0x6
     334:      	add	rsi, rdx
     337:      	vmovups	ymmword ptr [rsi + 0x20], ymm0
     33c:      	vmovups	ymmword ptr [rsi + 0x40], ymm4
     341:      	vmovups	ymmword ptr [rsi], ymm1
     345:      	mov	edi, 0x8
     34a:      	mov	esi, edi
     34c:      	shl	esi, 0x4
     34f:      	shl	edi, 0x2
     352:      	lea	rdi, [rdi + 2*rdi]
     356:      	mov	rbx, r9
     359:      	nop	dword ptr [rax]
     360:      	vmovss	xmm0, dword ptr [r11 + rsi + 0x8]
     367:      	vmovss	xmm1, dword ptr [r11 + rsi + 0x100]
     371:      	vmovsd	xmm2, qword ptr [r11 + rsi]
     377:      	vmovsd	xmm3, qword ptr [r11 + rsi + 0x104]
     381:      	vbroadcastss	xmm4, xmm2
     386:      	vblendps	xmm4, xmm4, xmm0, 0x1   # xmm4 = xmm0[0],xmm4[1,2,3]
     38c:      	vmulps	xmm5, xmm4, xmm3
     390:      	vinsertps	xmm4, xmm4, xmm2, 0x50 # xmm4 = xmm4[0],xmm2[1],xmm4[2,3]
     396:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     39b:      	vmovshdup	xmm6, xmm3      # xmm6 = xmm3[1,1,3,3]
     39f:      	vinsertps	xmm6, xmm6, xmm1, 0x10 # xmm6 = xmm6[0],xmm1[0],xmm6[2,3]
     3a5:      	vmulps	xmm4, xmm4, xmm6
     3a9:      	vsubps	xmm4, xmm5, xmm4
     3ad:      	vmovshdup	xmm5, xmm2      # xmm5 = xmm2[1,1,3,3]
     3b1:      	vmulss	xmm5, xmm5, xmm1
     3b5:      	vmulss	xmm7, xmm2, xmm3
     3b9:      	vsubss	xmm5, xmm5, xmm7
     3bd:      	vaddps	xmm4, xmm4, xmm4
     3c1:      	vaddss	xmm5, xmm5, xmm5
     3c5:      	vbroadcastss	xmm7, dword ptr [r11 + rsi + 0x10c]
     3cf:      	vmulps	xmm8, xmm7, xmm4
     3d3:      	vmulss	xmm7, xmm7, xmm5
     3d7:      	vaddps	xmm2, xmm8, xmm2
     3db:      	vaddss	xmm0, xmm0, xmm7
     3df:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     3e3:      	vmulps	xmm7, xmm3, xmm7
     3e7:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     3ed:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     3f2:      	vmulps	xmm5, xmm6, xmm5
     3f6:      	vsubps	xmm5, xmm7, xmm5
     3fa:      	vaddps	xmm2, xmm2, xmm5
     3fe:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     402:      	vmulss	xmm1, xmm1, xmm5
     406:      	vmulss	xmm3, xmm3, xmm4
     40a:      	vsubss	xmm1, xmm1, xmm3
     40e:      	vaddss	xmm0, xmm0, xmm1
     412:      	vmovlps	qword ptr [rbx + rdi - 0x8], xmm2
     418:      	vmovss	dword ptr [rbx + rdi], xmm0
     41d:      	add	rsi, 0x10
     421:      	add	rbx, 0xc
     425:      	cmp	rsi, 0x100
     42c:      	jne	0x360 <mag_rotateSSE2_Quatf16_independent+0x360>
     432:      	inc	r10
     435:      	add	r11, 0x200
     43c:      	add	r9, 0xc0
     443:      	cmp	r10, r8
     446:      	jne	0xb0 <mag_rotateSSE2_Quatf16_independent+0xb0>
     44c:      	vmovaps	xmm6, xmmword ptr [rsp + 0x40]
     452:      	vmovaps	xmm7, xmmword ptr [rsp + 0x50]
     458:      	vmovaps	xmm8, xmmword ptr [rsp + 0x60]
     45e:      	vmovaps	xmm9, xmmword ptr [rsp + 0x70]
     464:      	vmovaps	xmm10, xmmword ptr [rsp + 0x80]
     46d:      	vmovaps	xmm11, xmmword ptr [rsp + 0x90]
     476:      	vmovaps	xmm12, xmmword ptr [rsp + 0xa0]
     47f:      	vmovaps	xmm13, xmmword ptr [rsp + 0xb0]
     488:      	vmovaps	xmm14, xmmword ptr [rsp + 0xc0]
     491:      	vmovaps	xmm15, xmmword ptr [rsp + 0xd0]
     49a:      	add	rsp, 0xe0
     4a1:      	pop	rbx
     4a2:      	pop	rdi
     4a3:      	pop	rsi
     4a4:      	vzeroupper
     4a7:      	ret

0000000000000000 <dex_slerp_static_nearnegative_Quatd8_independent>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	rsi
       6:      	push	rdi
       7:      	push	rbx
       8:      	sub	rsp, 0x168
       f:      	lea	rbp, [rsp + 0x80]
      17:      	and	rsp, -0x20
      1b:      	mov	rax, qword ptr [rip]    # 0x22 <dex_slerp_static_nearnegative_Quatd8_independent+0x22>
		000000000000001e:  IMAGE_REL_AMD64_REL32	__security_cookie
      22:      	xor	rax, rbp
      25:      	mov	qword ptr [rsp + 0x160], rax
      2d:      	test	r8, r8
      30:      	je	0xfa <dex_slerp_static_nearnegative_Quatd8_independent+0xfa>
      36:      	mov	rsi, r8
      39:      	mov	rdi, rdx
      3c:      	mov	rbx, rcx
      3f:      	lea	r14, [rsp + 0x15f]
      47:      	lea	r15, [rsp + 0x40]
      4c:      	nop	dword ptr [rax]
      50:      	lea	r9, [rbx + 0x40]
      54:      	lea	r8, [rbx + 0x140]
      5b:      	mov	qword ptr [rsp + 0x20], rbx
      60:      	mov	rcx, r14
      63:      	mov	rdx, r15
      66:      	vzeroupper
      69:      	call	0x6e <dex_slerp_static_nearnegative_Quatd8_independent+0x6e>
		000000000000006a:  IMAGE_REL_AMD64_REL32	??$?RV?$Quaternion@VVec8d@@@dex@@V01@VVec8d@@@<lambda_1>@?0??gfx@?$Fixture@Uslerp_static_nearnegative_spec@quatbench@@N$07@quatbench@@SA@AEBV?$tuple@V?$Quaternion@VVec8d@@@dex@@V12@VVec8d@@@std@@@Z@QEBA?A?<auto>@@AEBV?$Quaternion@VVec8d@@@dex@@1AEBVVec8d@@@Z
      6e:      	vmovaps	ymm0, ymmword ptr [rsp + 0x120]
      77:      	vmovaps	ymmword ptr [rdi + 0xe0], ymm0
      7f:      	vmovaps	ymm0, ymmword ptr [rsp + 0x100]
      88:      	vmovaps	ymmword ptr [rdi + 0xc0], ymm0
      90:      	vmovaps	ymm0, ymmword ptr [rsp + 0xe0]
      99:      	vmovaps	ymmword ptr [rdi + 0xa0], ymm0
      a1:      	vmovaps	ymm0, ymmword ptr [rsp + 0xc0]
      aa:      	vmovaps	ymmword ptr [rdi + 0x80], ymm0
      b2:      	vmovaps	ymm0, ymmword ptr [rsp + 0x40]
      b8:      	vmovaps	ymm1, ymmword ptr [rsp + 0x60]
      be:      	vmovaps	ymm2, ymmword ptr [rsp + 0x80]
      c7:      	vmovaps	ymm3, ymmword ptr [rsp + 0xa0]
      d0:      	vmovaps	ymmword ptr [rdi + 0x60], ymm3
      d5:      	vmovaps	ymmword ptr [rdi + 0x40], ymm2
      da:      	vmovaps	ymmword ptr [rdi + 0x20], ymm1
      df:      	vmovaps	ymmword ptr [rdi], ymm0
      e3:      	add	rbx, 0x240
      ea:      	add	rdi, 0x100
      f1:      	dec	rsi
      f4:      	jne	0x50 <dex_slerp_static_nearnegative_Quatd8_independent+0x50>
      fa:      	mov	rcx, qword ptr [rsp + 0x160]
     102:      	xor	rcx, rbp
     105:      	cmp	rcx, qword ptr [rip]    # 0x10c <dex_slerp_static_nearnegative_Quatd8_independent+0x10c>
		0000000000000108:  IMAGE_REL_AMD64_REL32	__security_cookie
     10c:      	jne	0x121 <dex_slerp_static_nearnegative_Quatd8_independent+0x121>
     10e:      	lea	rsp, [rbp + 0xe8]
     115:      	pop	rbx
     116:      	pop	rdi
     117:      	pop	rsi
     118:      	pop	r14
     11a:      	pop	r15
     11c:      	pop	rbp
     11d:      	vzeroupper
     120:      	ret
     121:      	vzeroupper
     124:      	call	0x129 <dex_slerp_static_nearnegative_Quatd8_independent+0x129>
		0000000000000125:  IMAGE_REL_AMD64_REL32	__security_check_cookie
     129:      	int3

0000000000000000 <mag_slerp_static_nearnegative_Quatd8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0xd0
       e:      	vmovapd	xmmword ptr [rsp + 0xc0], xmm12
      17:      	vmovapd	xmmword ptr [rsp + 0xb0], xmm11
      20:      	vmovapd	xmmword ptr [rsp + 0xa0], xmm10
      29:      	vmovapd	xmmword ptr [rsp + 0x90], xmm9
      32:      	vmovapd	xmmword ptr [rsp + 0x80], xmm8
      3b:      	vmovapd	xmmword ptr [rsp + 0x70], xmm7
      41:      	vmovapd	xmmword ptr [rsp + 0x60], xmm6
      47:      	test	r8, r8
      4a:      	je	0x1c8 <mag_slerp_static_nearnegative_Quatd8_independent+0x1c8>
      50:      	mov	rsi, r8
      53:      	mov	rdi, rdx
      56:      	mov	rbx, rcx
      59:      	xor	r14d, r14d
      5c:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x65 <mag_slerp_static_nearnegative_Quatd8_independent+0x65>
		0000000000000061:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      65:      	vmovupd	ymmword ptr [rsp + 0x40], ymm0
      6b:      	vxorpd	xmm8, xmm8, xmm8
      70:      	vmovddup	xmm9, qword ptr [rip]   # xmm9 = mem[0,0]
                                                # 0x78 <mag_slerp_static_nearnegative_Quatd8_independent+0x78>
		0000000000000074:  IMAGE_REL_AMD64_REL32	__real@7fffffffffffffff
      78:      	vmovsd	xmm10, qword ptr [rip]  # 0x80 <mag_slerp_static_nearnegative_Quatd8_independent+0x80>
		000000000000007c:  IMAGE_REL_AMD64_REL32	__real@3fefffffffffffa6
      80:      	vmovsd	xmm11, qword ptr [rip]  # 0x88 <mag_slerp_static_nearnegative_Quatd8_independent+0x88>
		0000000000000084:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      88:      	jmp	0xaa <mag_slerp_static_nearnegative_Quatd8_independent+0xaa>
      8a:      	nop	word ptr [rax + rax]
      90:      	inc	r14
      93:      	add	rbx, 0x240
      9a:      	add	rdi, 0x100
      a1:      	cmp	r14, rsi
      a4:      	je	0x1c8 <mag_slerp_static_nearnegative_Quatd8_independent+0x1c8>
      aa:      	mov	r15d, 0x10
      b0:      	jmp	0x13d <mag_slerp_static_nearnegative_Quatd8_independent+0x13d>
      b5:      	nop	word ptr cs:[rax + rax]
      c0:      	vmovupd	ymmword ptr [rsp + 0x20], ymm4
      c6:      	vzeroupper
      c9:      	call	0xce <mag_slerp_static_nearnegative_Quatd8_independent+0xce>
		00000000000000ca:  IMAGE_REL_AMD64_REL32	acos
      ce:      	vmovapd	xmm6, xmm0
      d2:      	vsubsd	xmm0, xmm11, xmm12
      d7:      	vmulsd	xmm0, xmm0, xmm6
      db:      	call	0xe0 <mag_slerp_static_nearnegative_Quatd8_independent+0xe0>
		00000000000000dc:  IMAGE_REL_AMD64_REL32	sin
      e0:      	vmovapd	xmm7, xmm0
      e4:      	vmulsd	xmm0, xmm12, xmm6
      e8:      	call	0xed <mag_slerp_static_nearnegative_Quatd8_independent+0xed>
		00000000000000e9:  IMAGE_REL_AMD64_REL32	sin
      ed:      	vbroadcastsd	ymm1, xmm7
      f2:      	vmulpd	ymm1, ymm1, ymmword ptr [rsp + 0x20]
      f8:      	vbroadcastsd	ymm0, xmm0
      fd:      	vmulpd	ymm0, ymm0, ymmword ptr [rbx + 4*r15]
     103:      	vaddpd	ymm0, ymm1, ymm0
     107:      	vmovupd	ymmword ptr [rsp + 0x20], ymm0
     10d:      	vmovapd	xmm0, xmm6
     111:      	vzeroupper
     114:      	call	0x119 <mag_slerp_static_nearnegative_Quatd8_independent+0x119>
		0000000000000115:  IMAGE_REL_AMD64_REL32	sin
     119:      	vbroadcastsd	ymm0, xmm0
     11e:      	vmovupd	ymm1, ymmword ptr [rsp + 0x20]
     124:      	vdivpd	ymm0, ymm1, ymm0
     128:      	vmovupd	ymmword ptr [rdi + 4*r15 - 0x40], ymm0
     12f:      	add	r15, 0x8
     133:      	cmp	r15, 0x50
     137:      	je	0x90 <mag_slerp_static_nearnegative_Quatd8_independent+0x90>
     13d:      	vmovupd	ymm1, ymmword ptr [rbx + 4*r15]
     143:      	vmovupd	ymm4, ymmword ptr [rbx + 4*r15 + 0x100]
     14d:      	vmulpd	ymm0, ymm1, ymm4
     151:      	vaddsd	xmm2, xmm8, xmm0
     155:      	vshufpd	xmm3, xmm0, xmm0, 0x1   # xmm3 = xmm0[1,0]
     15a:      	vaddsd	xmm2, xmm2, xmm3
     15e:      	vextractf128	xmm0, ymm0, 0x1
     164:      	vaddsd	xmm2, xmm2, xmm0
     168:      	vshufpd	xmm0, xmm0, xmm0, 0x1   # xmm0 = xmm0[1,0]
     16d:      	vaddsd	xmm0, xmm2, xmm0
     171:      	vucomisd	xmm8, xmm0
     175:      	jbe	0x17d <mag_slerp_static_nearnegative_Quatd8_independent+0x17d>
     177:      	vxorpd	ymm4, ymm4, ymmword ptr [rsp + 0x40]
     17d:      	vmovsd	xmm12, qword ptr [rbx + r15 - 0x10]
     184:      	vandpd	xmm0, xmm9, xmm0
     188:      	vucomisd	xmm0, xmm10
     18d:      	jb	0xc0 <mag_slerp_static_nearnegative_Quatd8_independent+0xc0>
     193:      	vsubsd	xmm0, xmm11, xmm12
     198:      	vbroadcastsd	ymm0, xmm0
     19d:      	vmulpd	ymm0, ymm0, ymm4
     1a1:      	vbroadcastsd	ymm2, xmm12
     1a6:      	vmulpd	ymm1, ymm2, ymm1
     1aa:      	vaddpd	ymm0, ymm1, ymm0
     1ae:      	vmovupd	ymmword ptr [rdi + 4*r15 - 0x40], ymm0
     1b5:      	add	r15, 0x8
     1b9:      	cmp	r15, 0x50
     1bd:      	jne	0x13d <mag_slerp_static_nearnegative_Quatd8_independent+0x13d>
     1c3:      	jmp	0x90 <mag_slerp_static_nearnegative_Quatd8_independent+0x90>
     1c8:      	vmovaps	xmm6, xmmword ptr [rsp + 0x60]
     1ce:      	vmovaps	xmm7, xmmword ptr [rsp + 0x70]
     1d4:      	vmovaps	xmm8, xmmword ptr [rsp + 0x80]
     1dd:      	vmovaps	xmm9, xmmword ptr [rsp + 0x90]
     1e6:      	vmovaps	xmm10, xmmword ptr [rsp + 0xa0]
     1ef:      	vmovaps	xmm11, xmmword ptr [rsp + 0xb0]
     1f8:      	vmovaps	xmm12, xmmword ptr [rsp + 0xc0]
     201:      	add	rsp, 0xd0
     208:      	pop	rbx
     209:      	pop	rdi
     20a:      	pop	rsi
     20b:      	pop	r14
     20d:      	pop	r15
     20f:      	vzeroupper
     212:      	ret

0000000000000000 <dex_normalize_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x5d <dex_normalize_Quatf_independent+0x5d>
       5:      	xor	eax, eax
       7:      	vmovss	xmm0, dword ptr [rip]   # 0xf <dex_normalize_Quatf_independent+0xf>
		000000000000000b:  IMAGE_REL_AMD64_REL32	__real@34000000
       f:      	vmovss	xmm1, dword ptr [rip]   # 0x17 <dex_normalize_Quatf_independent+0x17>
		0000000000000013:  IMAGE_REL_AMD64_REL32	__real@3f800000
      17:      	nop	word ptr [rax + rax]
      20:      	vmovaps	xmm2, xmmword ptr [rcx + rax]
      25:      	vmulps	xmm3, xmm2, xmm2
      29:      	vshufpd	xmm4, xmm3, xmm3, 0x1   # xmm4 = xmm3[1,0]
      2e:      	vaddps	xmm3, xmm3, xmm4
      32:      	vmovshdup	xmm4, xmm3      # xmm4 = xmm3[1,1,3,3]
      36:      	vaddss	xmm3, xmm3, xmm4
      3a:      	vsqrtss	xmm3, xmm3, xmm3
      3e:      	vaddss	xmm3, xmm3, xmm0
      42:      	vdivss	xmm3, xmm1, xmm3
      46:      	vbroadcastss	xmm3, xmm3
      4b:      	vmulps	xmm2, xmm2, xmm3
      4f:      	vmovaps	xmmword ptr [rdx + rax], xmm2
      54:      	add	rax, 0x10
      58:      	dec	r8
      5b:      	jne	0x20 <dex_normalize_Quatf_independent+0x20>
      5d:      	ret

0000000000000000 <mag_normalize_Quatf_independent>:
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
      4b:      	je	0xbe <mag_normalize_Quatf_independent+0xbe>
      4d:      	cmp	r8, 0x8
      51:      	jb	0x77 <mag_normalize_Quatf_independent+0x77>
      53:      	mov	rax, r8
      56:      	shl	rax, 0x4
      5a:      	lea	r9, [rdx + rax]
      5e:      	add	rax, rcx
      61:      	cmp	rdx, rax
      64:      	setb	al
      67:      	cmp	rcx, r9
      6a:      	setb	r9b
      6e:      	test	al, r9b
      71:      	je	0x10a <mag_normalize_Quatf_independent+0x10a>
      77:      	xor	eax, eax
      79:      	sub	r8, rax
      7c:      	shl	rax, 0x4
      80:      	vmovups	xmm0, xmmword ptr [rcx + rax]
      85:      	vmulps	xmm1, xmm0, xmm0
      89:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      8e:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      93:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      97:      	vaddss	xmm1, xmm1, xmm4
      9b:      	vaddss	xmm1, xmm1, xmm3
      9f:      	vaddss	xmm1, xmm1, xmm2
      a3:      	vsqrtss	xmm1, xmm1, xmm1
      a7:      	vbroadcastss	xmm1, xmm1
      ac:      	vdivps	xmm0, xmm0, xmm1
      b0:      	vmovups	xmmword ptr [rdx + rax], xmm0
      b5:      	add	rax, 0x10
      b9:      	dec	r8
      bc:      	jne	0x80 <mag_normalize_Quatf_independent+0x80>
      be:      	vmovaps	xmm6, xmmword ptr [rsp]
      c3:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      c9:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      cf:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      d5:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      db:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      e1:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      e7:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
      ed:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
      f6:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
      ff:      	add	rsp, 0xa8
     106:      	vzeroupper
     109:      	ret
     10a:      	mov	rax, r8
     10d:      	and	rax, -0x8
     111:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x11a <mag_normalize_Quatf_independent+0x11a>
		0000000000000116:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     11a:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x123 <mag_normalize_Quatf_independent+0x123>
		000000000000011f:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     123:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x12c <mag_normalize_Quatf_independent+0x12c>
		0000000000000128:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     12c:      	xor	r9d, r9d
     12f:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x138 <mag_normalize_Quatf_independent+0x138>
		0000000000000134:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     138:      	mov	r10, rax
     13b:      	nop	dword ptr [rax + rax]
     140:      	vmovups	ymm4, ymmword ptr [rcx + r9]
     146:      	vmovups	ymm7, ymmword ptr [rcx + r9 + 0x20]
     14d:      	vmovups	ymm6, ymmword ptr [rcx + r9 + 0x40]
     154:      	vmovups	ymm8, ymmword ptr [rcx + r9 + 0x60]
     15b:      	vpermps	ymm5, ymm0, ymm8
     160:      	vpermps	ymm9, ymm0, ymm6
     165:      	vblendps	ymm5, ymm9, ymm5, 0xc0  # ymm5 = ymm9[0,1,2,3,4,5],ymm5[6,7]
     16b:      	vmovups	xmm9, xmmword ptr [rcx + r9]
     171:      	vmovups	xmm10, xmmword ptr [rcx + r9 + 0x10]
     178:      	vmovups	xmm11, xmmword ptr [rcx + r9 + 0x20]
     17f:      	vunpcklps	xmm12, xmm9, xmm10 # xmm12 = xmm9[0],xmm10[0],xmm9[1],xmm10[1]
     184:      	vpermps	ymm13, ymm0, ymm7
     189:      	vblendps	xmm12, xmm13, xmm12, 0x3 # xmm12 = xmm12[0,1],xmm13[2,3]
     18f:      	vblendps	ymm5, ymm12, ymm5, 0xf0 # ymm5 = ymm12[0,1,2,3],ymm5[4,5,6,7]
     195:      	vpermps	ymm12, ymm1, ymm8
     19a:      	vpermps	ymm13, ymm1, ymm6
     19f:      	vblendps	ymm12, ymm13, ymm12, 0xc0 # ymm12 = ymm13[0,1,2,3,4,5],ymm12[6,7]
     1a5:      	vmovups	xmm13, xmmword ptr [rcx + r9 + 0x30]
     1ac:      	vunpcklps	xmm14, xmm11, xmm13 # xmm14 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     1b1:      	vpermps	ymm15, ymm1, ymm4
     1b6:      	vblendps	xmm14, xmm14, xmm15, 0x3 # xmm14 = xmm15[0,1],xmm14[2,3]
     1bc:      	vblendps	ymm12, ymm14, ymm12, 0xf0 # ymm12 = ymm14[0,1,2,3],ymm12[4,5,6,7]
     1c2:      	vpermps	ymm14, ymm2, ymm8
     1c7:      	vpermps	ymm15, ymm2, ymm6
     1cc:      	vblendps	ymm14, ymm15, ymm14, 0xc0 # ymm14 = ymm15[0,1,2,3,4,5],ymm14[6,7]
     1d2:      	vunpckhps	xmm9, xmm9, xmm10 # xmm9 = xmm9[2],xmm10[2],xmm9[3],xmm10[3]
     1d7:      	vpermps	ymm7, ymm2, ymm7
     1dc:      	vblendps	xmm7, xmm7, xmm9, 0x3   # xmm7 = xmm9[0,1],xmm7[2,3]
     1e2:      	vblendps	ymm7, ymm7, ymm14, 0xf0 # ymm7 = ymm7[0,1,2,3],ymm14[4,5,6,7]
     1e8:      	vpermps	ymm8, ymm3, ymm8
     1ed:      	vpermps	ymm6, ymm3, ymm6
     1f2:      	vblendps	ymm6, ymm6, ymm8, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm8[6,7]
     1f8:      	vunpckhps	xmm8, xmm11, xmm13 # xmm8 = xmm11[2],xmm13[2],xmm11[3],xmm13[3]
     1fd:      	vpermps	ymm4, ymm3, ymm4
     202:      	vblendps	xmm4, xmm8, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm8[2,3]
     208:      	vblendps	ymm4, ymm4, ymm6, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm6[4,5,6,7]
     20e:      	vmulps	ymm6, ymm5, ymm5
     212:      	vmulps	ymm8, ymm12, ymm12
     217:      	vaddps	ymm6, ymm8, ymm6
     21b:      	vmulps	ymm8, ymm7, ymm7
     21f:      	vaddps	ymm6, ymm8, ymm6
     223:      	vmulps	ymm8, ymm4, ymm4
     227:      	vaddps	ymm6, ymm8, ymm6
     22b:      	vsqrtps	ymm6, ymm6
     22f:      	vdivps	ymm5, ymm5, ymm6
     233:      	vdivps	ymm8, ymm12, ymm6
     237:      	vdivps	ymm7, ymm7, ymm6
     23b:      	vdivps	ymm4, ymm4, ymm6
     23f:      	vunpcklps	xmm6, xmm7, xmm4 # xmm6 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     243:      	vpermpd	ymm6, ymm6, 0x60        # ymm6 = ymm6[0,0,2,1]
     249:      	vunpcklps	xmm9, xmm5, xmm8 # xmm9 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
     24e:      	vpermpd	ymm9, ymm9, 0xd4        # ymm9 = ymm9[0,1,1,3]
     254:      	vblendps	ymm6, ymm9, ymm6, 0xcc  # ymm6 = ymm9[0,1],ymm6[2,3],ymm9[4,5],ymm6[6,7]
     25a:      	vunpckhps	xmm9, xmm7, xmm4 # xmm9 = xmm7[2],xmm4[2],xmm7[3],xmm4[3]
     25e:      	vpermpd	ymm9, ymm9, 0x60        # ymm9 = ymm9[0,0,2,1]
     264:      	vunpckhps	xmm10, xmm5, xmm8 # xmm10 = xmm5[2],xmm8[2],xmm5[3],xmm8[3]
     269:      	vpermpd	ymm10, ymm10, 0xd4      # ymm10 = ymm10[0,1,1,3]
     26f:      	vblendps	ymm9, ymm10, ymm9, 0xcc # ymm9 = ymm10[0,1],ymm9[2,3],ymm10[4,5],ymm9[6,7]
     275:      	vunpckhps	ymm10, ymm7, ymm4 # ymm10 = ymm7[2],ymm4[2],ymm7[3],ymm4[3],ymm7[6],ymm4[6],ymm7[7],ymm4[7]
     279:      	vpermpd	ymm10, ymm10, 0xe8      # ymm10 = ymm10[0,2,2,3]
     27f:      	vunpckhps	ymm11, ymm5, ymm8 # ymm11 = ymm5[2],ymm8[2],ymm5[3],ymm8[3],ymm5[6],ymm8[6],ymm5[7],ymm8[7]
     284:      	vpermpd	ymm11, ymm11, 0xf6      # ymm11 = ymm11[2,1,3,3]
     28a:      	vblendps	ymm10, ymm11, ymm10, 0xcc # ymm10 = ymm11[0,1],ymm10[2,3],ymm11[4,5],ymm10[6,7]
     290:      	vunpcklps	ymm4, ymm7, ymm4 # ymm4 = ymm7[0],ymm4[0],ymm7[1],ymm4[1],ymm7[4],ymm4[4],ymm7[5],ymm4[5]
     294:      	vpermpd	ymm4, ymm4, 0xe8        # ymm4 = ymm4[0,2,2,3]
     29a:      	vunpcklps	ymm5, ymm5, ymm8 # ymm5 = ymm5[0],ymm8[0],ymm5[1],ymm8[1],ymm5[4],ymm8[4],ymm5[5],ymm8[5]
     29f:      	vpermpd	ymm5, ymm5, 0xf6        # ymm5 = ymm5[2,1,3,3]
     2a5:      	vblendps	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
     2ab:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm4
     2b2:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm10
     2b9:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm9
     2c0:      	vmovups	ymmword ptr [rdx + r9], ymm6
     2c6:      	sub	r9, -0x80
     2ca:      	add	r10, -0x8
     2ce:      	jne	0x140 <mag_normalize_Quatf_independent+0x140>
     2d4:      	cmp	r8, rax
     2d7:      	je	0xbe <mag_normalize_Quatf_independent+0xbe>
     2dd:      	jmp	0x79 <mag_normalize_Quatf_independent+0x79>

0000000000000000 <dex_normalize_Quatf_dependent>:
       0:      	test	r8, r8
       3:      	je	0x7c <dex_normalize_Quatf_dependent+0x7c>
       5:      	add	rcx, 0x8
       9:      	vmovss	xmm3, dword ptr [rip]   # 0x11 <dex_normalize_Quatf_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <dex_normalize_Quatf_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3c800000
      19:      	vmovss	xmm1, dword ptr [rip]   # 0x21 <dex_normalize_Quatf_dependent+0x21>
		000000000000001d:  IMAGE_REL_AMD64_REL32	__real@34000000
      21:      	vmovss	xmm2, dword ptr [rip]   # 0x29 <dex_normalize_Quatf_dependent+0x29>
		0000000000000025:  IMAGE_REL_AMD64_REL32	__real@3f800000
      29:      	nop	dword ptr [rax]
      30:      	vmulss	xmm3, xmm3, xmm0
      34:      	vaddss	xmm3, xmm3, dword ptr [rcx - 0x8]
      39:      	vinsertps	xmm3, xmm3, dword ptr [rcx - 0x4], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
      40:      	vmovhps	xmm3, xmm3, qword ptr [rcx] # xmm3 = xmm3[0,1],mem[0,1]
      44:      	vmulps	xmm4, xmm3, xmm3
      48:      	vshufpd	xmm5, xmm4, xmm4, 0x1   # xmm5 = xmm4[1,0]
      4d:      	vaddps	xmm4, xmm4, xmm5
      51:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
      55:      	vaddss	xmm4, xmm4, xmm5
      59:      	vsqrtss	xmm4, xmm4, xmm4
      5d:      	vaddss	xmm4, xmm4, xmm1
      61:      	vdivss	xmm4, xmm2, xmm4
      65:      	vbroadcastss	xmm4, xmm4
      6a:      	vmulps	xmm3, xmm3, xmm4
      6e:      	add	rcx, 0x10
      72:      	dec	r8
      75:      	jne	0x30 <dex_normalize_Quatf_dependent+0x30>
      77:      	vmovaps	xmmword ptr [rdx], xmm3
      7b:      	ret
      7c:      	vmovaps	xmm3, xmmword ptr [rip] # 0x84 <dex_normalize_Quatf_dependent+0x84>
		0000000000000080:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      84:      	vmovaps	xmmword ptr [rdx], xmm3
      88:      	ret

0000000000000000 <mag_normalize_Quatf_dependent>:
       0:      	test	r8, r8
       3:      	je	0x7b <mag_normalize_Quatf_dependent+0x7b>
       5:      	add	rcx, 0x8
       9:      	vmovss	xmm1, dword ptr [rip]   # 0x11 <mag_normalize_Quatf_dependent+0x11>
		000000000000000d:  IMAGE_REL_AMD64_REL32	__real@3e800000
      11:      	vmovss	xmm0, dword ptr [rip]   # 0x19 <mag_normalize_Quatf_dependent+0x19>
		0000000000000015:  IMAGE_REL_AMD64_REL32	__real@3c800000
      19:      	nop	dword ptr [rax]
      20:      	vmovss	xmm2, dword ptr [rcx - 0x4]
      25:      	vmulss	xmm1, xmm1, xmm0
      29:      	vaddss	xmm1, xmm1, dword ptr [rcx - 0x8]
      2e:      	vmovsd	xmm3, qword ptr [rcx]
      32:      	vmulss	xmm4, xmm1, xmm1
      36:      	vmulss	xmm5, xmm2, xmm2
      3a:      	vaddss	xmm4, xmm4, xmm5
      3e:      	vmulps	xmm5, xmm3, xmm3
      42:      	vaddss	xmm4, xmm4, xmm5
      46:      	vmovshdup	xmm5, xmm5      # xmm5 = xmm5[1,1,3,3]
      4a:      	vaddss	xmm4, xmm4, xmm5
      4e:      	vsqrtss	xmm4, xmm4, xmm4
      52:      	vdivss	xmm1, xmm1, xmm4
      56:      	add	rcx, 0x10
      5a:      	dec	r8
      5d:      	jne	0x20 <mag_normalize_Quatf_dependent+0x20>
      5f:      	vdivss	xmm0, xmm2, xmm4
      63:      	vbroadcastss	xmm2, xmm4
      68:      	vdivps	xmm2, xmm3, xmm2
      6c:      	vinsertps	xmm0, xmm1, xmm0, 0x10 # xmm0 = xmm1[0],xmm0[0],xmm1[2,3]
      72:      	vmovlhps	xmm0, xmm0, xmm2        # xmm0 = xmm0[0],xmm2[0]
      76:      	vmovups	xmmword ptr [rdx], xmm0
      7a:      	ret
      7b:      	vmovaps	xmm0, xmmword ptr [rip] # 0x83 <mag_normalize_Quatf_dependent+0x83>
		000000000000007f:  IMAGE_REL_AMD64_REL32	__xmm@3f800000000000000000000000000000
      83:      	vmovups	xmmword ptr [rdx], xmm0
      87:      	ret

0000000000000000 <dex_normalizex_Quatf8_independent>:
       0:      	sub	rsp, 0x58
       4:      	vmovaps	xmmword ptr [rsp + 0x40], xmm10
       a:      	vmovaps	xmmword ptr [rsp + 0x30], xmm9
      10:      	vmovaps	xmmword ptr [rsp + 0x20], xmm8
      16:      	vmovaps	xmmword ptr [rsp + 0x10], xmm7
      1c:      	vmovaps	xmmword ptr [rsp], xmm6
      21:      	test	r8, r8
      24:      	je	0xc9 <dex_normalizex_Quatf8_independent+0xc9>
      2a:      	mov	eax, 0x60
      2f:      	vxorps	xmm0, xmm0, xmm0
      33:      	vbroadcastss	ymm1, dword ptr [rip] # 0x3c <dex_normalizex_Quatf8_independent+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	__real@3f800000
      3c:      	vbroadcastss	ymm2, dword ptr [rip] # 0x45 <dex_normalizex_Quatf8_independent+0x45>
		0000000000000041:  IMAGE_REL_AMD64_REL32	__real@4b000000
      45:      	nop	word ptr cs:[rax + rax]
      50:      	vmovaps	ymm3, ymmword ptr [rcx + rax - 0x60]
      56:      	vmovaps	ymm4, ymmword ptr [rcx + rax - 0x40]
      5c:      	vmovaps	ymm5, ymmword ptr [rcx + rax - 0x20]
      62:      	vmovaps	ymm6, ymmword ptr [rcx + rax]
      67:      	vmulps	ymm7, ymm6, ymm6
      6b:      	vmulps	ymm8, ymm5, ymm5
      6f:      	vmulps	ymm9, ymm4, ymm4
      73:      	vmulps	ymm10, ymm3, ymm3
      77:      	vaddps	ymm9, ymm10, ymm9
      7c:      	vaddps	ymm8, ymm9, ymm8
      81:      	vaddps	ymm7, ymm8, ymm7
      85:      	vsqrtps	ymm8, ymm7
      89:      	vdivps	ymm8, ymm1, ymm8
      8e:      	vcmpeqps	ymm7, ymm7, ymm0
      93:      	vblendvps	ymm7, ymm8, ymm2, ymm7
      99:      	vmulps	ymm3, ymm3, ymm7
      9d:      	vmulps	ymm4, ymm4, ymm7
      a1:      	vmulps	ymm5, ymm5, ymm7
      a5:      	vmulps	ymm6, ymm6, ymm7
      a9:      	vmovaps	ymmword ptr [rdx + rax - 0x60], ymm3
      af:      	vmovaps	ymmword ptr [rdx + rax - 0x40], ymm4
      b5:      	vmovaps	ymmword ptr [rdx + rax - 0x20], ymm5
      bb:      	vmovaps	ymmword ptr [rdx + rax], ymm6
      c0:      	sub	rax, -0x80
      c4:      	dec	r8
      c7:      	jne	0x50 <dex_normalizex_Quatf8_independent+0x50>
      c9:      	vmovaps	xmm6, xmmword ptr [rsp]
      ce:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      d4:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      da:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      e0:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      e6:      	add	rsp, 0x58
      ea:      	vzeroupper
      ed:      	ret

0000000000000000 <mag_normalizex_Quatf8_independent>:
       0:      	test	r8, r8
       3:      	je	0x203 <mag_normalizex_Quatf8_independent+0x203>
       9:      	cmp	r8, 0x4
       d:      	jb	0x33 <mag_normalizex_Quatf8_independent+0x33>
       f:      	mov	rax, r8
      12:      	shl	rax, 0x7
      16:      	lea	r9, [rdx + rax]
      1a:      	add	rax, rcx
      1d:      	cmp	rdx, rax
      20:      	setb	al
      23:      	cmp	rcx, r9
      26:      	setb	r9b
      2a:      	test	al, r9b
      2d:      	je	0x204 <mag_normalizex_Quatf8_independent+0x204>
      33:      	xor	eax, eax
      35:      	sub	r8, rax
      38:      	shl	rax, 0x7
      3c:      	or	rax, 0x70
      40:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x70]
      46:      	vmulps	xmm1, xmm0, xmm0
      4a:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      4f:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      54:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      58:      	vaddss	xmm1, xmm1, xmm4
      5c:      	vaddss	xmm1, xmm1, xmm3
      60:      	vaddss	xmm1, xmm1, xmm2
      64:      	vsqrtss	xmm1, xmm1, xmm1
      68:      	vbroadcastss	xmm1, xmm1
      6d:      	vdivps	xmm0, xmm0, xmm1
      71:      	vmovups	xmmword ptr [rdx + rax - 0x70], xmm0
      77:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x60]
      7d:      	vmulps	xmm1, xmm0, xmm0
      81:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      86:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      8b:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      8f:      	vaddss	xmm1, xmm1, xmm4
      93:      	vaddss	xmm1, xmm1, xmm3
      97:      	vaddss	xmm1, xmm1, xmm2
      9b:      	vsqrtss	xmm1, xmm1, xmm1
      9f:      	vbroadcastss	xmm1, xmm1
      a4:      	vdivps	xmm0, xmm0, xmm1
      a8:      	vmovups	xmmword ptr [rdx + rax - 0x60], xmm0
      ae:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x50]
      b4:      	vmulps	xmm1, xmm0, xmm0
      b8:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      bd:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      c2:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      c6:      	vaddss	xmm1, xmm1, xmm4
      ca:      	vaddss	xmm1, xmm1, xmm3
      ce:      	vaddss	xmm1, xmm1, xmm2
      d2:      	vsqrtss	xmm1, xmm1, xmm1
      d6:      	vbroadcastss	xmm1, xmm1
      db:      	vdivps	xmm0, xmm0, xmm1
      df:      	vmovups	xmmword ptr [rdx + rax - 0x50], xmm0
      e5:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x40]
      eb:      	vmulps	xmm1, xmm0, xmm0
      ef:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      f4:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      f9:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      fd:      	vaddss	xmm1, xmm1, xmm4
     101:      	vaddss	xmm1, xmm1, xmm3
     105:      	vaddss	xmm1, xmm1, xmm2
     109:      	vsqrtss	xmm1, xmm1, xmm1
     10d:      	vbroadcastss	xmm1, xmm1
     112:      	vdivps	xmm0, xmm0, xmm1
     116:      	vmovups	xmmword ptr [rdx + rax - 0x40], xmm0
     11c:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x30]
     122:      	vmulps	xmm1, xmm0, xmm0
     126:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     12b:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     130:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     134:      	vaddss	xmm1, xmm1, xmm4
     138:      	vaddss	xmm1, xmm1, xmm3
     13c:      	vaddss	xmm1, xmm1, xmm2
     140:      	vsqrtss	xmm1, xmm1, xmm1
     144:      	vbroadcastss	xmm1, xmm1
     149:      	vdivps	xmm0, xmm0, xmm1
     14d:      	vmovups	xmmword ptr [rdx + rax - 0x30], xmm0
     153:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x20]
     159:      	vmulps	xmm1, xmm0, xmm0
     15d:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     162:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     167:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     16b:      	vaddss	xmm1, xmm1, xmm4
     16f:      	vaddss	xmm1, xmm1, xmm3
     173:      	vaddss	xmm1, xmm1, xmm2
     177:      	vsqrtss	xmm1, xmm1, xmm1
     17b:      	vbroadcastss	xmm1, xmm1
     180:      	vdivps	xmm0, xmm0, xmm1
     184:      	vmovups	xmmword ptr [rdx + rax - 0x20], xmm0
     18a:      	vmovups	xmm0, xmmword ptr [rcx + rax - 0x10]
     190:      	vmulps	xmm1, xmm0, xmm0
     194:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     199:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     19e:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     1a2:      	vaddss	xmm1, xmm1, xmm4
     1a6:      	vaddss	xmm1, xmm1, xmm3
     1aa:      	vaddss	xmm1, xmm1, xmm2
     1ae:      	vsqrtss	xmm1, xmm1, xmm1
     1b2:      	vbroadcastss	xmm1, xmm1
     1b7:      	vdivps	xmm0, xmm0, xmm1
     1bb:      	vmovups	xmmword ptr [rdx + rax - 0x10], xmm0
     1c1:      	vmovups	xmm0, xmmword ptr [rcx + rax]
     1c6:      	vmulps	xmm1, xmm0, xmm0
     1ca:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
     1cf:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     1d4:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
     1d8:      	vaddss	xmm1, xmm1, xmm4
     1dc:      	vaddss	xmm1, xmm1, xmm3
     1e0:      	vaddss	xmm1, xmm1, xmm2
     1e4:      	vsqrtss	xmm1, xmm1, xmm1
     1e8:      	vbroadcastss	xmm1, xmm1
     1ed:      	vdivps	xmm0, xmm0, xmm1
     1f1:      	vmovups	xmmword ptr [rdx + rax], xmm0
     1f6:      	sub	rax, -0x80
     1fa:      	dec	r8
     1fd:      	jne	0x40 <mag_normalizex_Quatf8_independent+0x40>
     203:      	ret
     204:      	mov	rax, r8
     207:      	and	rax, -0x4
     20b:      	lea	r9, [rcx + 0x1fc]
     212:      	xor	r10d, r10d
     215:      	mov	r11, rax
     218:      	nop	dword ptr [rax + rax]
     220:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1fc]
     22a:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1f8]
     234:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1f4]
     23e:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1f0]
     248:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x17c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     253:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xfc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     25e:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x7c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     266:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x178], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     271:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xf8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     27c:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x78], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     284:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x174], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     28f:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xf4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     29a:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x74], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     2a2:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x170], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     2ad:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xf0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     2b8:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x70], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     2c0:      	vmulps	xmm4, xmm0, xmm0
     2c4:      	vmulps	xmm5, xmm1, xmm1
     2c8:      	vaddps	xmm4, xmm4, xmm5
     2cc:      	vmulps	xmm5, xmm2, xmm2
     2d0:      	vaddps	xmm4, xmm4, xmm5
     2d4:      	vmulps	xmm5, xmm3, xmm3
     2d8:      	vaddps	xmm4, xmm4, xmm5
     2dc:      	vsqrtps	xmm4, xmm4
     2e0:      	vdivps	xmm0, xmm0, xmm4
     2e4:      	vdivps	xmm1, xmm1, xmm4
     2e8:      	vdivps	xmm2, xmm2, xmm4
     2ec:      	vdivps	xmm3, xmm3, xmm4
     2f0:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     2f4:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     2f8:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     2fd:      	vmovups	xmmword ptr [rdx + r10], xmm4
     303:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     309:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     30e:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     314:      	vmovups	xmmword ptr [rdx + r10 + 0x80], xmm4
     31e:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     322:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     328:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     32e:      	vmovups	xmmword ptr [rdx + r10 + 0x100], xmm4
     338:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     33d:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     342:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     348:      	vmovups	xmmword ptr [rdx + r10 + 0x180], xmm0
     352:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1ec]
     35c:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1e8]
     366:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1e4]
     370:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1e0]
     37a:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x16c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     385:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xec], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     390:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x6c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     398:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x168], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     3a3:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xe8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     3ae:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x68], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     3b6:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x164], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     3c1:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xe4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     3cc:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x64], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     3d4:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x160], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     3df:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xe0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     3ea:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x60], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     3f2:      	vmulps	xmm4, xmm0, xmm0
     3f6:      	vmulps	xmm5, xmm1, xmm1
     3fa:      	vaddps	xmm4, xmm4, xmm5
     3fe:      	vmulps	xmm5, xmm2, xmm2
     402:      	vaddps	xmm4, xmm4, xmm5
     406:      	vmulps	xmm5, xmm3, xmm3
     40a:      	vaddps	xmm4, xmm4, xmm5
     40e:      	vsqrtps	xmm4, xmm4
     412:      	vdivps	xmm0, xmm0, xmm4
     416:      	vdivps	xmm1, xmm1, xmm4
     41a:      	vdivps	xmm2, xmm2, xmm4
     41e:      	vdivps	xmm3, xmm3, xmm4
     422:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     426:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     42a:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     42f:      	vmovups	xmmword ptr [rdx + r10 + 0x10], xmm4
     436:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     43c:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     441:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     447:      	vmovups	xmmword ptr [rdx + r10 + 0x90], xmm4
     451:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     455:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     45b:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     461:      	vmovups	xmmword ptr [rdx + r10 + 0x110], xmm4
     46b:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     470:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     475:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     47b:      	vmovups	xmmword ptr [rdx + r10 + 0x190], xmm0
     485:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1dc]
     48f:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1d8]
     499:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1d4]
     4a3:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1d0]
     4ad:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x15c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     4b8:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xdc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     4c3:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x5c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     4cb:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x158], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     4d6:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xd8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     4e1:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x58], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     4e9:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x154], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     4f4:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xd4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     4ff:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x54], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     507:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x150], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     512:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xd0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     51d:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x50], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     525:      	vmulps	xmm4, xmm0, xmm0
     529:      	vmulps	xmm5, xmm1, xmm1
     52d:      	vaddps	xmm4, xmm4, xmm5
     531:      	vmulps	xmm5, xmm2, xmm2
     535:      	vaddps	xmm4, xmm4, xmm5
     539:      	vmulps	xmm5, xmm3, xmm3
     53d:      	vaddps	xmm4, xmm4, xmm5
     541:      	vsqrtps	xmm4, xmm4
     545:      	vdivps	xmm0, xmm0, xmm4
     549:      	vdivps	xmm1, xmm1, xmm4
     54d:      	vdivps	xmm2, xmm2, xmm4
     551:      	vdivps	xmm3, xmm3, xmm4
     555:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     559:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     55d:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     562:      	vmovups	xmmword ptr [rdx + r10 + 0x20], xmm4
     569:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     56f:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     574:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     57a:      	vmovups	xmmword ptr [rdx + r10 + 0xa0], xmm4
     584:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     588:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     58e:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     594:      	vmovups	xmmword ptr [rdx + r10 + 0x120], xmm4
     59e:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     5a3:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     5a8:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     5ae:      	vmovups	xmmword ptr [rdx + r10 + 0x1a0], xmm0
     5b8:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1cc]
     5c2:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1c8]
     5cc:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1c4]
     5d6:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1c0]
     5e0:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x14c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     5eb:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xcc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     5f6:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x4c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     5fe:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x148], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     609:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xc8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     614:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x48], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     61c:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x144], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     627:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xc4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     632:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x44], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     63a:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x140], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     645:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xc0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     650:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x40], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     658:      	vmulps	xmm4, xmm0, xmm0
     65c:      	vmulps	xmm5, xmm1, xmm1
     660:      	vaddps	xmm4, xmm4, xmm5
     664:      	vmulps	xmm5, xmm2, xmm2
     668:      	vaddps	xmm4, xmm4, xmm5
     66c:      	vmulps	xmm5, xmm3, xmm3
     670:      	vaddps	xmm4, xmm4, xmm5
     674:      	vsqrtps	xmm4, xmm4
     678:      	vdivps	xmm0, xmm0, xmm4
     67c:      	vdivps	xmm1, xmm1, xmm4
     680:      	vdivps	xmm2, xmm2, xmm4
     684:      	vdivps	xmm3, xmm3, xmm4
     688:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     68c:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     690:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     695:      	vmovups	xmmword ptr [rdx + r10 + 0x30], xmm4
     69c:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     6a2:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     6a7:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     6ad:      	vmovups	xmmword ptr [rdx + r10 + 0xb0], xmm4
     6b7:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     6bb:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     6c1:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     6c7:      	vmovups	xmmword ptr [rdx + r10 + 0x130], xmm4
     6d1:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     6d6:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     6db:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     6e1:      	vmovups	xmmword ptr [rdx + r10 + 0x1b0], xmm0
     6eb:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1bc]
     6f5:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1b8]
     6ff:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1b4]
     709:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1b0]
     713:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x13c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     71e:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xbc], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     729:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x3c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     731:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x138], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     73c:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xb8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     747:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x38], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     74f:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x134], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     75a:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xb4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     765:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x34], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     76d:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x130], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     778:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xb0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     783:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x30], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     78b:      	vmulps	xmm4, xmm0, xmm0
     78f:      	vmulps	xmm5, xmm1, xmm1
     793:      	vaddps	xmm4, xmm4, xmm5
     797:      	vmulps	xmm5, xmm2, xmm2
     79b:      	vaddps	xmm4, xmm4, xmm5
     79f:      	vmulps	xmm5, xmm3, xmm3
     7a3:      	vaddps	xmm4, xmm4, xmm5
     7a7:      	vsqrtps	xmm4, xmm4
     7ab:      	vdivps	xmm0, xmm0, xmm4
     7af:      	vdivps	xmm1, xmm1, xmm4
     7b3:      	vdivps	xmm2, xmm2, xmm4
     7b7:      	vdivps	xmm3, xmm3, xmm4
     7bb:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     7bf:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     7c3:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     7c8:      	vmovups	xmmword ptr [rdx + r10 + 0x40], xmm4
     7cf:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     7d5:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     7da:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     7e0:      	vmovups	xmmword ptr [rdx + r10 + 0xc0], xmm4
     7ea:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     7ee:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     7f4:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     7fa:      	vmovups	xmmword ptr [rdx + r10 + 0x140], xmm4
     804:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     809:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     80e:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     814:      	vmovups	xmmword ptr [rdx + r10 + 0x1c0], xmm0
     81e:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x1ac]
     828:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x1a8]
     832:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x1a4]
     83c:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x1a0]
     846:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x12c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     851:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xac], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     85c:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x2c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     864:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x128], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     86f:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0xa8], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     87a:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x28], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     882:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x124], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     88d:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0xa4], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     898:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x24], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     8a0:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x120], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     8ab:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0xa0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     8b6:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x20], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     8be:      	vmulps	xmm4, xmm0, xmm0
     8c2:      	vmulps	xmm5, xmm1, xmm1
     8c6:      	vaddps	xmm4, xmm4, xmm5
     8ca:      	vmulps	xmm5, xmm2, xmm2
     8ce:      	vaddps	xmm4, xmm4, xmm5
     8d2:      	vmulps	xmm5, xmm3, xmm3
     8d6:      	vaddps	xmm4, xmm4, xmm5
     8da:      	vsqrtps	xmm4, xmm4
     8de:      	vdivps	xmm0, xmm0, xmm4
     8e2:      	vdivps	xmm1, xmm1, xmm4
     8e6:      	vdivps	xmm2, xmm2, xmm4
     8ea:      	vdivps	xmm3, xmm3, xmm4
     8ee:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     8f2:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     8f6:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     8fb:      	vmovups	xmmword ptr [rdx + r10 + 0x50], xmm4
     902:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     908:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     90d:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     913:      	vmovups	xmmword ptr [rdx + r10 + 0xd0], xmm4
     91d:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     921:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     927:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     92d:      	vmovups	xmmword ptr [rdx + r10 + 0x150], xmm4
     937:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     93c:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     941:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     947:      	vmovups	xmmword ptr [rdx + r10 + 0x1d0], xmm0
     951:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x19c]
     95b:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x198]
     965:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x194]
     96f:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x190]
     979:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x11c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     984:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x9c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     98f:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x1c], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     997:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x118], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     9a2:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x98], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     9ad:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x18], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     9b5:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x114], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     9c0:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x94], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     9cb:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x14], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     9d3:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x110], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     9de:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x90], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     9e9:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     9f1:      	vmulps	xmm4, xmm0, xmm0
     9f5:      	vmulps	xmm5, xmm1, xmm1
     9f9:      	vaddps	xmm4, xmm4, xmm5
     9fd:      	vmulps	xmm5, xmm2, xmm2
     a01:      	vaddps	xmm4, xmm4, xmm5
     a05:      	vmulps	xmm5, xmm3, xmm3
     a09:      	vaddps	xmm4, xmm4, xmm5
     a0d:      	vsqrtps	xmm4, xmm4
     a11:      	vdivps	xmm0, xmm0, xmm4
     a15:      	vdivps	xmm1, xmm1, xmm4
     a19:      	vdivps	xmm2, xmm2, xmm4
     a1d:      	vdivps	xmm3, xmm3, xmm4
     a21:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     a25:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     a29:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     a2e:      	vmovups	xmmword ptr [rdx + r10 + 0x60], xmm4
     a35:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     a3b:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     a40:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     a46:      	vmovups	xmmword ptr [rdx + r10 + 0xe0], xmm4
     a50:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     a54:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     a5a:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     a60:      	vmovups	xmmword ptr [rdx + r10 + 0x160], xmm4
     a6a:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     a6f:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     a74:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     a7a:      	vmovups	xmmword ptr [rdx + r10 + 0x1e0], xmm0
     a84:      	vmovss	xmm0, dword ptr [r9 + r10 - 0x18c]
     a8e:      	vmovss	xmm1, dword ptr [r9 + r10 - 0x188]
     a98:      	vmovss	xmm2, dword ptr [r9 + r10 - 0x184]
     aa2:      	vmovss	xmm3, dword ptr [r9 + r10 - 0x180]
     aac:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x10c], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     ab7:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0x8c], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     ac2:      	vinsertps	xmm0, xmm0, dword ptr [r9 + r10 - 0xc], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     aca:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x108], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     ad5:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x88], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     ae0:      	vinsertps	xmm1, xmm1, dword ptr [r9 + r10 - 0x8], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     ae8:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x104], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     af3:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x84], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     afe:      	vinsertps	xmm2, xmm2, dword ptr [r9 + r10 - 0x4], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     b06:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x100], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     b11:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10 - 0x80], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     b19:      	vinsertps	xmm3, xmm3, dword ptr [r9 + r10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     b20:      	vmulps	xmm4, xmm0, xmm0
     b24:      	vmulps	xmm5, xmm1, xmm1
     b28:      	vaddps	xmm4, xmm4, xmm5
     b2c:      	vmulps	xmm5, xmm2, xmm2
     b30:      	vaddps	xmm4, xmm4, xmm5
     b34:      	vmulps	xmm5, xmm3, xmm3
     b38:      	vaddps	xmm4, xmm4, xmm5
     b3c:      	vsqrtps	xmm4, xmm4
     b40:      	vdivps	xmm0, xmm0, xmm4
     b44:      	vdivps	xmm1, xmm1, xmm4
     b48:      	vdivps	xmm2, xmm2, xmm4
     b4c:      	vdivps	xmm3, xmm3, xmm4
     b50:      	vmovlhps	xmm4, xmm3, xmm2        # xmm4 = xmm3[0],xmm2[0]
     b54:      	vunpcklps	xmm5, xmm0, xmm1 # xmm5 = xmm0[0],xmm1[0],xmm0[1],xmm1[1]
     b58:      	vshufps	xmm4, xmm5, xmm4, 0x24  # xmm4 = xmm5[0,1],xmm4[2,0]
     b5d:      	vmovups	xmmword ptr [rdx + r10 + 0x70], xmm4
     b64:      	vinsertps	xmm4, xmm1, xmm0, 0x4c # xmm4 = xmm0[1],xmm1[1],zero,zero
     b6a:      	vshufps	xmm4, xmm4, xmm2, 0xd4  # xmm4 = xmm4[0,1],xmm2[1,3]
     b6f:      	vinsertps	xmm4, xmm4, xmm3, 0x70 # xmm4 = xmm4[0,1,2],xmm3[1]
     b75:      	vmovups	xmmword ptr [rdx + r10 + 0xf0], xmm4
     b7f:      	vunpckhps	xmm4, xmm0, xmm1 # xmm4 = xmm0[2],xmm1[2],xmm0[3],xmm1[3]
     b83:      	vblendps	xmm4, xmm2, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm2[2,3]
     b89:      	vinsertps	xmm4, xmm4, xmm3, 0xb0 # xmm4 = xmm4[0,1,2],xmm3[2]
     b8f:      	vmovups	xmmword ptr [rdx + r10 + 0x170], xmm4
     b99:      	vshufps	xmm0, xmm1, xmm0, 0x33  # xmm0 = xmm1[3,0],xmm0[3,0]
     b9e:      	vshufps	xmm0, xmm0, xmm2, 0xf2  # xmm0 = xmm0[2,0],xmm2[3,3]
     ba3:      	vblendps	xmm0, xmm0, xmm3, 0x8   # xmm0 = xmm0[0,1,2],xmm3[3]
     ba9:      	vmovups	xmmword ptr [rdx + r10 + 0x1f0], xmm0
     bb3:      	add	r10, 0x200
     bba:      	add	r11, -0x4
     bbe:      	jne	0x220 <mag_normalizex_Quatf8_independent+0x220>
     bc4:      	cmp	r8, rax
     bc7:      	je	0x203 <mag_normalizex_Quatf8_independent+0x203>
     bcd:      	jmp	0x35 <mag_normalizex_Quatf8_independent+0x35>

0000000000000000 <dex_normalizedx_Quatf_independent>:
       0:      	test	r8, r8
       3:      	je	0x60 <dex_normalizedx_Quatf_independent+0x60>
       5:      	xor	eax, eax
       7:      	vxorps	xmm0, xmm0, xmm0
       b:      	vbroadcastss	xmm1, dword ptr [rip] # 0x14 <dex_normalizedx_Quatf_independent+0x14>
		0000000000000010:  IMAGE_REL_AMD64_REL32	__real@34000000
      14:      	nop	word ptr cs:[rax + rax]
      20:      	vmovaps	xmm2, xmmword ptr [rcx + rax]
      25:      	vmulps	xmm3, xmm2, xmm2
      29:      	vshufpd	xmm4, xmm3, xmm3, 0x1   # xmm4 = xmm3[1,0]
      2e:      	vaddps	xmm3, xmm3, xmm4
      32:      	vmovshdup	xmm4, xmm3      # xmm4 = xmm3[1,1,3,3]
      36:      	vaddss	xmm3, xmm3, xmm4
      3a:      	vsqrtss	xmm4, xmm3, xmm3
      3e:      	vcmpeqss	xmm3, xmm3, xmm0
      43:      	vblendvps	xmm3, xmm4, xmm1, xmm3
      49:      	vbroadcastss	xmm3, xmm3
      4e:      	vdivps	xmm2, xmm2, xmm3
      52:      	vmovaps	xmmword ptr [rdx + rax], xmm2
      57:      	add	rax, 0x10
      5b:      	dec	r8
      5e:      	jne	0x20 <dex_normalizedx_Quatf_independent+0x20>
      60:      	ret

0000000000000000 <mag_normalizedx_Quatf_independent>:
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
      4b:      	je	0xbe <mag_normalizedx_Quatf_independent+0xbe>
      4d:      	cmp	r8, 0x8
      51:      	jb	0x77 <mag_normalizedx_Quatf_independent+0x77>
      53:      	mov	rax, r8
      56:      	shl	rax, 0x4
      5a:      	lea	r9, [rdx + rax]
      5e:      	add	rax, rcx
      61:      	cmp	rdx, rax
      64:      	setb	al
      67:      	cmp	rcx, r9
      6a:      	setb	r9b
      6e:      	test	al, r9b
      71:      	je	0x10a <mag_normalizedx_Quatf_independent+0x10a>
      77:      	xor	eax, eax
      79:      	sub	r8, rax
      7c:      	shl	rax, 0x4
      80:      	vmovups	xmm0, xmmword ptr [rcx + rax]
      85:      	vmulps	xmm1, xmm0, xmm0
      89:      	vshufps	xmm2, xmm1, xmm1, 0xff  # xmm2 = xmm1[3,3,3,3]
      8e:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
      93:      	vmovshdup	xmm4, xmm1      # xmm4 = xmm1[1,1,3,3]
      97:      	vaddss	xmm1, xmm1, xmm4
      9b:      	vaddss	xmm1, xmm1, xmm3
      9f:      	vaddss	xmm1, xmm1, xmm2
      a3:      	vsqrtss	xmm1, xmm1, xmm1
      a7:      	vbroadcastss	xmm1, xmm1
      ac:      	vdivps	xmm0, xmm0, xmm1
      b0:      	vmovups	xmmword ptr [rdx + rax], xmm0
      b5:      	add	rax, 0x10
      b9:      	dec	r8
      bc:      	jne	0x80 <mag_normalizedx_Quatf_independent+0x80>
      be:      	vmovaps	xmm6, xmmword ptr [rsp]
      c3:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      c9:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
      cf:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
      d5:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
      db:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
      e1:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
      e7:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
      ed:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
      f6:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
      ff:      	add	rsp, 0xa8
     106:      	vzeroupper
     109:      	ret
     10a:      	mov	rax, r8
     10d:      	and	rax, -0x8
     111:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x11a <mag_normalizedx_Quatf_independent+0x11a>
		0000000000000116:  IMAGE_REL_AMD64_REL32	__real@0000000400000000
     11a:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x123 <mag_normalizedx_Quatf_independent+0x123>
		000000000000011f:  IMAGE_REL_AMD64_REL32	__real@0000000500000001
     123:      	vbroadcastsd	ymm2, qword ptr [rip] # 0x12c <mag_normalizedx_Quatf_independent+0x12c>
		0000000000000128:  IMAGE_REL_AMD64_REL32	__real@0000000600000002
     12c:      	xor	r9d, r9d
     12f:      	vbroadcastsd	ymm3, qword ptr [rip] # 0x138 <mag_normalizedx_Quatf_independent+0x138>
		0000000000000134:  IMAGE_REL_AMD64_REL32	__real@0000000700000003
     138:      	mov	r10, rax
     13b:      	nop	dword ptr [rax + rax]
     140:      	vmovups	ymm4, ymmword ptr [rcx + r9]
     146:      	vmovups	ymm7, ymmword ptr [rcx + r9 + 0x20]
     14d:      	vmovups	ymm6, ymmword ptr [rcx + r9 + 0x40]
     154:      	vmovups	ymm8, ymmword ptr [rcx + r9 + 0x60]
     15b:      	vpermps	ymm5, ymm0, ymm8
     160:      	vpermps	ymm9, ymm0, ymm6
     165:      	vblendps	ymm5, ymm9, ymm5, 0xc0  # ymm5 = ymm9[0,1,2,3,4,5],ymm5[6,7]
     16b:      	vmovups	xmm9, xmmword ptr [rcx + r9]
     171:      	vmovups	xmm10, xmmword ptr [rcx + r9 + 0x10]
     178:      	vmovups	xmm11, xmmword ptr [rcx + r9 + 0x20]
     17f:      	vunpcklps	xmm12, xmm9, xmm10 # xmm12 = xmm9[0],xmm10[0],xmm9[1],xmm10[1]
     184:      	vpermps	ymm13, ymm0, ymm7
     189:      	vblendps	xmm12, xmm13, xmm12, 0x3 # xmm12 = xmm12[0,1],xmm13[2,3]
     18f:      	vblendps	ymm5, ymm12, ymm5, 0xf0 # ymm5 = ymm12[0,1,2,3],ymm5[4,5,6,7]
     195:      	vpermps	ymm12, ymm1, ymm8
     19a:      	vpermps	ymm13, ymm1, ymm6
     19f:      	vblendps	ymm12, ymm13, ymm12, 0xc0 # ymm12 = ymm13[0,1,2,3,4,5],ymm12[6,7]
     1a5:      	vmovups	xmm13, xmmword ptr [rcx + r9 + 0x30]
     1ac:      	vunpcklps	xmm14, xmm11, xmm13 # xmm14 = xmm11[0],xmm13[0],xmm11[1],xmm13[1]
     1b1:      	vpermps	ymm15, ymm1, ymm4
     1b6:      	vblendps	xmm14, xmm14, xmm15, 0x3 # xmm14 = xmm15[0,1],xmm14[2,3]
     1bc:      	vblendps	ymm12, ymm14, ymm12, 0xf0 # ymm12 = ymm14[0,1,2,3],ymm12[4,5,6,7]
     1c2:      	vpermps	ymm14, ymm2, ymm8
     1c7:      	vpermps	ymm15, ymm2, ymm6
     1cc:      	vblendps	ymm14, ymm15, ymm14, 0xc0 # ymm14 = ymm15[0,1,2,3,4,5],ymm14[6,7]
     1d2:      	vunpckhps	xmm9, xmm9, xmm10 # xmm9 = xmm9[2],xmm10[2],xmm9[3],xmm10[3]
     1d7:      	vpermps	ymm7, ymm2, ymm7
     1dc:      	vblendps	xmm7, xmm7, xmm9, 0x3   # xmm7 = xmm9[0,1],xmm7[2,3]
     1e2:      	vblendps	ymm7, ymm7, ymm14, 0xf0 # ymm7 = ymm7[0,1,2,3],ymm14[4,5,6,7]
     1e8:      	vpermps	ymm8, ymm3, ymm8
     1ed:      	vpermps	ymm6, ymm3, ymm6
     1f2:      	vblendps	ymm6, ymm6, ymm8, 0xc0  # ymm6 = ymm6[0,1,2,3,4,5],ymm8[6,7]
     1f8:      	vunpckhps	xmm8, xmm11, xmm13 # xmm8 = xmm11[2],xmm13[2],xmm11[3],xmm13[3]
     1fd:      	vpermps	ymm4, ymm3, ymm4
     202:      	vblendps	xmm4, xmm8, xmm4, 0x3   # xmm4 = xmm4[0,1],xmm8[2,3]
     208:      	vblendps	ymm4, ymm4, ymm6, 0xf0  # ymm4 = ymm4[0,1,2,3],ymm6[4,5,6,7]
     20e:      	vmulps	ymm6, ymm5, ymm5
     212:      	vmulps	ymm8, ymm12, ymm12
     217:      	vaddps	ymm6, ymm8, ymm6
     21b:      	vmulps	ymm8, ymm7, ymm7
     21f:      	vaddps	ymm6, ymm8, ymm6
     223:      	vmulps	ymm8, ymm4, ymm4
     227:      	vaddps	ymm6, ymm8, ymm6
     22b:      	vsqrtps	ymm6, ymm6
     22f:      	vdivps	ymm5, ymm5, ymm6
     233:      	vdivps	ymm8, ymm12, ymm6
     237:      	vdivps	ymm7, ymm7, ymm6
     23b:      	vdivps	ymm4, ymm4, ymm6
     23f:      	vunpcklps	xmm6, xmm7, xmm4 # xmm6 = xmm7[0],xmm4[0],xmm7[1],xmm4[1]
     243:      	vpermpd	ymm6, ymm6, 0x60        # ymm6 = ymm6[0,0,2,1]
     249:      	vunpcklps	xmm9, xmm5, xmm8 # xmm9 = xmm5[0],xmm8[0],xmm5[1],xmm8[1]
     24e:      	vpermpd	ymm9, ymm9, 0xd4        # ymm9 = ymm9[0,1,1,3]
     254:      	vblendps	ymm6, ymm9, ymm6, 0xcc  # ymm6 = ymm9[0,1],ymm6[2,3],ymm9[4,5],ymm6[6,7]
     25a:      	vunpckhps	xmm9, xmm7, xmm4 # xmm9 = xmm7[2],xmm4[2],xmm7[3],xmm4[3]
     25e:      	vpermpd	ymm9, ymm9, 0x60        # ymm9 = ymm9[0,0,2,1]
     264:      	vunpckhps	xmm10, xmm5, xmm8 # xmm10 = xmm5[2],xmm8[2],xmm5[3],xmm8[3]
     269:      	vpermpd	ymm10, ymm10, 0xd4      # ymm10 = ymm10[0,1,1,3]
     26f:      	vblendps	ymm9, ymm10, ymm9, 0xcc # ymm9 = ymm10[0,1],ymm9[2,3],ymm10[4,5],ymm9[6,7]
     275:      	vunpckhps	ymm10, ymm7, ymm4 # ymm10 = ymm7[2],ymm4[2],ymm7[3],ymm4[3],ymm7[6],ymm4[6],ymm7[7],ymm4[7]
     279:      	vpermpd	ymm10, ymm10, 0xe8      # ymm10 = ymm10[0,2,2,3]
     27f:      	vunpckhps	ymm11, ymm5, ymm8 # ymm11 = ymm5[2],ymm8[2],ymm5[3],ymm8[3],ymm5[6],ymm8[6],ymm5[7],ymm8[7]
     284:      	vpermpd	ymm11, ymm11, 0xf6      # ymm11 = ymm11[2,1,3,3]
     28a:      	vblendps	ymm10, ymm11, ymm10, 0xcc # ymm10 = ymm11[0,1],ymm10[2,3],ymm11[4,5],ymm10[6,7]
     290:      	vunpcklps	ymm4, ymm7, ymm4 # ymm4 = ymm7[0],ymm4[0],ymm7[1],ymm4[1],ymm7[4],ymm4[4],ymm7[5],ymm4[5]
     294:      	vpermpd	ymm4, ymm4, 0xe8        # ymm4 = ymm4[0,2,2,3]
     29a:      	vunpcklps	ymm5, ymm5, ymm8 # ymm5 = ymm5[0],ymm8[0],ymm5[1],ymm8[1],ymm5[4],ymm8[4],ymm5[5],ymm8[5]
     29f:      	vpermpd	ymm5, ymm5, 0xf6        # ymm5 = ymm5[2,1,3,3]
     2a5:      	vblendps	ymm4, ymm5, ymm4, 0xcc  # ymm4 = ymm5[0,1],ymm4[2,3],ymm5[4,5],ymm4[6,7]
     2ab:      	vmovups	ymmword ptr [rdx + r9 + 0x40], ymm4
     2b2:      	vmovups	ymmword ptr [rdx + r9 + 0x60], ymm10
     2b9:      	vmovups	ymmword ptr [rdx + r9 + 0x20], ymm9
     2c0:      	vmovups	ymmword ptr [rdx + r9], ymm6
     2c6:      	sub	r9, -0x80
     2ca:      	add	r10, -0x8
     2ce:      	jne	0x140 <mag_normalizedx_Quatf_independent+0x140>
     2d4:      	cmp	r8, rax
     2d7:      	je	0xbe <mag_normalizedx_Quatf_independent+0xbe>
     2dd:      	jmp	0x79 <mag_normalizedx_Quatf_independent+0x79>

0000000000000000 <dex_general_rotate_Quatf8_independent>:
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
      52:      	je	0x1e1 <dex_general_rotate_Quatf8_independent+0x1e1>
      58:      	add	rcx, 0xe0
      5f:      	add	rdx, 0x40
      63:      	vbroadcastss	ymm0, dword ptr [rip] # 0x6c <dex_general_rotate_Quatf8_independent+0x6c>
		0000000000000068:  IMAGE_REL_AMD64_REL32	__real@80000000
      6c:      	vmovups	ymmword ptr [rsp], ymm0
      71:      	nop	word ptr cs:[rax + rax]
      80:      	vmovaps	ymm2, ymmword ptr [rcx - 0x20]
      85:      	vmovaps	ymm9, ymmword ptr [rcx - 0xe0]
      8d:      	vmovaps	ymm10, ymmword ptr [rcx - 0xc0]
      95:      	vmovaps	ymm11, ymmword ptr [rcx - 0xa0]
      9d:      	vmovaps	ymm6, ymmword ptr [rcx - 0x60]
      a2:      	vmulps	ymm5, ymm10, ymm2
      a6:      	vmovaps	ymm4, ymmword ptr [rcx - 0x40]
      ab:      	vmulps	ymm12, ymm11, ymm4
      af:      	vxorps	xmm1, xmm1, xmm1
      b3:      	vmulps	ymm8, ymm6, ymm1
      b7:      	vmovaps	ymm3, ymmword ptr [rcx]
      bb:      	vmulps	ymm13, ymm9, ymm3
      bf:      	vmulps	ymm7, ymm9, ymm2
      c3:      	vmulps	ymm14, ymm4, ymm1
      c7:      	vmulps	ymm15, ymm11, ymm6
      cb:      	vmulps	ymm0, ymm10, ymm3
      cf:      	vaddps	ymm13, ymm8, ymm13
      d4:      	vsubps	ymm0, ymm0, ymm15
      d9:      	vmulps	ymm8, ymm2, ymm1
      dd:      	vmulps	ymm15, ymm10, ymm6
      e1:      	vaddps	ymm12, ymm12, ymm13
      e6:      	vmulps	ymm13, ymm11, ymm3
      ea:      	vaddps	ymm13, ymm15, ymm13
      ef:      	vmulps	ymm15, ymm9, ymm4
      f3:      	vaddps	ymm0, ymm14, ymm0
      f7:      	vmulps	ymm11, ymm11, ymm2
      fb:      	vmulps	ymm10, ymm10, ymm4
      ff:      	vmulps	ymm9, ymm9, ymm6
     103:      	vsubps	ymm13, ymm13, ymm15
     108:      	vmulps	ymm14, ymm3, ymm1
     10c:      	vsubps	ymm9, ymm14, ymm9
     111:      	vmovups	ymm1, ymmword ptr [rsp]
     116:      	vxorps	ymm14, ymm6, ymm1
     11a:      	vsubps	ymm9, ymm9, ymm10
     11f:      	vmulps	ymm6, ymm6, ymm6
     123:      	vmulps	ymm10, ymm4, ymm4
     127:      	vaddps	ymm6, ymm10, ymm6
     12b:      	vsubps	ymm5, ymm12, ymm5
     12f:      	vmulps	ymm10, ymm2, ymm2
     133:      	vaddps	ymm6, ymm10, ymm6
     137:      	vmulps	ymm10, ymm3, ymm3
     13b:      	vaddps	ymm0, ymm7, ymm0
     13f:      	vaddps	ymm6, ymm10, ymm6
     143:      	vdivps	ymm7, ymm14, ymm6
     147:      	vxorps	ymm4, ymm4, ymm1
     14b:      	vdivps	ymm4, ymm4, ymm6
     14f:      	vxorps	ymm2, ymm2, ymm1
     153:      	vdivps	ymm2, ymm2, ymm6
     157:      	vdivps	ymm3, ymm3, ymm6
     15b:      	vaddps	ymm6, ymm8, ymm13
     160:      	vsubps	ymm8, ymm9, ymm11
     165:      	vmulps	ymm9, ymm6, ymm4
     169:      	vmulps	ymm10, ymm0, ymm2
     16d:      	vmulps	ymm11, ymm5, ymm3
     171:      	vmulps	ymm12, ymm8, ymm7
     175:      	vmulps	ymm13, ymm6, ymm7
     179:      	vmulps	ymm14, ymm5, ymm2
     17d:      	vaddps	ymm11, ymm12, ymm11
     182:      	vmulps	ymm12, ymm8, ymm4
     186:      	vsubps	ymm12, ymm12, ymm14
     18b:      	vmulps	ymm14, ymm0, ymm3
     18f:      	vaddps	ymm10, ymm10, ymm11
     194:      	vaddps	ymm11, ymm14, ymm12
     199:      	vmulps	ymm3, ymm6, ymm3
     19d:      	vmulps	ymm0, ymm0, ymm7
     1a1:      	vsubps	ymm6, ymm10, ymm9
     1a6:      	vmulps	ymm4, ymm5, ymm4
     1aa:      	vmulps	ymm2, ymm8, ymm2
     1ae:      	vaddps	ymm2, ymm2, ymm4
     1b2:      	vaddps	ymm4, ymm13, ymm11
     1b7:      	vsubps	ymm0, ymm2, ymm0
     1bb:      	vaddps	ymm0, ymm3, ymm0
     1bf:      	vmovaps	ymmword ptr [rdx - 0x40], ymm6
     1c4:      	vmovaps	ymmword ptr [rdx - 0x20], ymm4
     1c9:      	vmovaps	ymmword ptr [rdx], ymm0
     1cd:      	add	rcx, 0x100
     1d4:      	add	rdx, 0x60
     1d8:      	dec	r8
     1db:      	jne	0x80 <dex_general_rotate_Quatf8_independent+0x80>
     1e1:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     1e7:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     1ed:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     1f3:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     1f9:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     1ff:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     205:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     20e:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     217:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     220:      	vmovaps	xmm15, xmmword ptr [rsp + 0xb0]
     229:      	add	rsp, 0xc8
     230:      	vzeroupper
     233:      	ret

0000000000000000 <mag_general_rotate_Quatf8_independent>:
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
      39:      	je	0x1f8 <mag_general_rotate_Quatf8_independent+0x1f8>
      3f:      	add	rcx, 0x8c
      46:      	add	rdx, 0x8
      4a:      	xor	eax, eax
      4c:      	vxorps	xmm0, xmm0, xmm0
      50:      	vbroadcastss	xmm1, dword ptr [rip] # 0x59 <mag_general_rotate_Quatf8_independent+0x59>
		0000000000000055:  IMAGE_REL_AMD64_REL32	__real@80000000
      59:      	vxorps	xmm2, xmm2, xmm2
      5d:      	nop	dword ptr [rax]
      60:      	mov	r9, -0x80
      67:      	mov	r10, rdx
      6a:      	nop	word ptr [rax + rax]
      70:      	vmovss	xmm5, dword ptr [rcx + r9 - 0x4]
      77:      	vbroadcastss	xmm3, dword ptr [rcx + r9 + 0x80]
      81:      	vmulss	xmm4, xmm5, xmm3
      85:      	vmovss	xmm6, dword ptr [rcx + r9 + 0x7c]
      8c:      	vmulss	xmm7, xmm6, xmm0
      90:      	vaddss	xmm8, xmm4, xmm7
      94:      	vmovsd	xmm9, qword ptr [rcx + r9 - 0xc]
      9b:      	vmulps	xmm4, xmm9, xmm3
      9f:      	vmovsd	xmm7, qword ptr [rcx + r9 + 0x74]
      a6:      	vmulps	xmm10, xmm7, xmm2
      aa:      	vaddps	xmm4, xmm10, xmm4
      ae:      	vbroadcastss	xmm10, xmm9
      b3:      	vblendps	xmm10, xmm10, xmm5, 0x1 # xmm10 = xmm5[0],xmm10[1,2,3]
      b9:      	vmovsd	xmm11, qword ptr [rcx + r9 + 0x78]
      c0:      	vmulps	xmm12, xmm10, xmm11
      c5:      	vinsertps	xmm10, xmm10, xmm9, 0x50 # xmm10 = xmm10[0],xmm9[1],xmm10[2,3]
      cb:      	vshufps	xmm10, xmm10, xmm10, 0xe1 # xmm10 = xmm10[1,0,2,3]
      d1:      	vinsertps	xmm11, xmm7, xmm11, 0x50 # xmm11 = xmm7[0],xmm11[1],xmm7[2,3]
      d7:      	vshufps	xmm11, xmm11, xmm11, 0xe1 # xmm11 = xmm11[1,0,2,3]
      dd:      	vmulps	xmm10, xmm10, xmm11
      e2:      	vsubps	xmm10, xmm12, xmm10
      e7:      	vaddps	xmm4, xmm10, xmm4
      eb:      	vmovshdup	xmm10, xmm9     # xmm10 = xmm9[1,1,3,3]
      f0:      	vmulss	xmm11, xmm10, xmm7
      f4:      	vmovshdup	xmm12, xmm7     # xmm12 = xmm7[1,1,3,3]
      f8:      	vmulss	xmm13, xmm9, xmm12
      fd:      	vsubss	xmm11, xmm11, xmm13
     102:      	vaddss	xmm8, xmm11, xmm8
     107:      	vmulss	xmm9, xmm9, xmm7
     10b:      	vaddss	xmm9, xmm9, xmm0
     10f:      	vmulss	xmm10, xmm10, xmm12
     114:      	vaddss	xmm9, xmm9, xmm10
     119:      	vmulss	xmm10, xmm3, xmm0
     11d:      	vmulss	xmm5, xmm5, xmm6
     121:      	vaddss	xmm5, xmm9, xmm5
     125:      	vxorps	xmm9, xmm6, xmm1
     129:      	vmulss	xmm6, xmm6, xmm6
     12d:      	vsubss	xmm5, xmm10, xmm5
     131:      	vmulss	xmm10, xmm7, xmm7
     135:      	vmulss	xmm11, xmm12, xmm12
     13a:      	vaddss	xmm10, xmm10, xmm11
     13f:      	vmulss	xmm11, xmm3, xmm3
     143:      	vxorps	xmm7, xmm7, xmm1
     147:      	vaddss	xmm6, xmm10, xmm6
     14b:      	vaddss	xmm6, xmm11, xmm6
     14f:      	vbroadcastss	xmm10, xmm6
     154:      	vdivps	xmm7, xmm7, xmm10
     159:      	vdivss	xmm9, xmm9, xmm6
     15d:      	vdivss	xmm3, xmm3, xmm6
     161:      	vbroadcastss	xmm6, xmm5
     166:      	vmulps	xmm6, xmm6, xmm7
     16a:      	vmulss	xmm5, xmm9, xmm5
     16e:      	vbroadcastss	xmm10, xmm3
     173:      	vmulps	xmm10, xmm10, xmm4
     177:      	vaddps	xmm6, xmm10, xmm6
     17b:      	vmulss	xmm3, xmm8, xmm3
     17f:      	vaddss	xmm3, xmm5, xmm3
     183:      	vmovshdup	xmm5, xmm4      # xmm5 = xmm4[1,1,3,3]
     187:      	vinsertps	xmm10, xmm5, xmm8, 0x10 # xmm10 = xmm5[0],xmm8[0],xmm5[2,3]
     18d:      	vunpcklps	xmm11, xmm9, xmm7 # xmm11 = xmm9[0],xmm7[0],xmm9[1],xmm7[1]
     191:      	vmulps	xmm10, xmm10, xmm11
     196:      	vunpcklps	xmm8, xmm8, xmm4 # xmm8 = xmm8[0],xmm4[0],xmm8[1],xmm4[1]
     19a:      	vblendps	xmm9, xmm9, xmm7, 0x2   # xmm9 = xmm9[0],xmm7[1],xmm9[2,3]
     1a0:      	vshufps	xmm9, xmm9, xmm9, 0xe1  # xmm9 = xmm9[1,0,2,3]
     1a6:      	vmulps	xmm8, xmm8, xmm9
     1ab:      	vsubps	xmm8, xmm10, xmm8
     1b0:      	vaddps	xmm6, xmm8, xmm6
     1b4:      	vmulss	xmm5, xmm5, xmm7
     1b8:      	vmovshdup	xmm7, xmm7      # xmm7 = xmm7[1,1,3,3]
     1bc:      	vmulss	xmm4, xmm4, xmm7
     1c0:      	vsubss	xmm4, xmm4, xmm5
     1c4:      	vaddss	xmm3, xmm4, xmm3
     1c8:      	vmovlps	qword ptr [r10 - 0x8], xmm6
     1ce:      	vmovss	dword ptr [r10], xmm3
     1d3:      	add	r10, 0xc
     1d7:      	add	r9, 0x10
     1db:      	jne	0x70 <mag_general_rotate_Quatf8_independent+0x70>
     1e1:      	inc	rax
     1e4:      	add	rcx, 0x100
     1eb:      	add	rdx, 0x60
     1ef:      	cmp	rax, r8
     1f2:      	jne	0x60 <mag_general_rotate_Quatf8_independent+0x60>
     1f8:      	vmovaps	xmm6, xmmword ptr [rsp]
     1fd:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     203:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     209:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     20f:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     215:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     21b:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     221:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     227:      	add	rsp, 0x88
     22e:      	ret

0000000000000000 <dex_rotateSSE2_Quatd_independent>:
       0:      	sub	rsp, 0x18
       4:      	vmovapd	xmmword ptr [rsp], xmm6
       9:      	test	r8, r8
       c:      	je	0xcc <dex_rotateSSE2_Quatd_independent+0xcc>
      12:      	xor	eax, eax
      14:      	nop	word ptr cs:[rax + rax]
      20:      	vmovapd	xmm0, xmmword ptr [rcx + 2*rax + 0x20]
      26:      	vmovapd	ymm1, ymmword ptr [rcx + 2*rax]
      2b:      	vbroadcastsd	ymm2, qword ptr [rcx + 2*rax + 0x30]
      32:      	vblendpd	ymm0, ymm0, ymm2, 0x4   # ymm0 = ymm0[0,1],ymm2[2],ymm0[3]
      38:      	vpermpd	ymm2, ymm0, 0x9         # ymm2 = ymm0[1,2,0,0]
      3e:      	vpermpd	ymm3, ymm1, 0xc9        # ymm3 = ymm1[1,2,0,3]
      44:      	vpermpd	ymm0, ymm0, 0x12        # ymm0 = ymm0[2,0,1,0]
      4a:      	vpermpd	ymm4, ymm1, 0xd2        # ymm4 = ymm1[2,0,1,3]
      50:      	vmulpd	ymm3, ymm3, ymm0
      54:      	vmulpd	ymm4, ymm4, ymm2
      58:      	vsubpd	ymm3, ymm4, ymm3
      5c:      	vextractf128	xmm4, ymm3, 0x1
      62:      	vaddpd	xmm3, xmm3, xmm3
      66:      	vaddsd	xmm4, xmm4, xmm4
      6a:      	vmovddup	xmm5, qword ptr [rcx + 2*rax + 0x38] # xmm5 = mem[0,0]
      70:      	vmulsd	xmm6, xmm5, xmm4
      74:      	vmulpd	xmm5, xmm5, xmm3
      78:      	vbroadcastsd	ymm6, xmm6
      7d:      	vblendpd	ymm5, ymm5, ymm6, 0x4   # ymm5 = ymm5[0,1],ymm6[2],ymm5[3]
      83:      	vaddpd	ymm1, ymm1, ymm5
      87:      	vbroadcastsd	ymm4, xmm4
      8c:      	vblendpd	ymm3, ymm3, ymm4, 0x4   # ymm3 = ymm3[0,1],ymm4[2],ymm3[3]
      92:      	vpermpd	ymm4, ymm3, 0xc9        # ymm4 = ymm3[1,2,0,3]
      98:      	vpermpd	ymm3, ymm3, 0xd2        # ymm3 = ymm3[2,0,1,3]
      9e:      	vmulpd	ymm0, ymm0, ymm4
      a2:      	vmulpd	ymm2, ymm2, ymm3
      a6:      	vsubpd	ymm0, ymm2, ymm0
      aa:      	vaddpd	ymm0, ymm1, ymm0
      ae:      	vextractf128	xmm1, ymm0, 0x1
      b4:      	vmovapd	xmmword ptr [rdx + rax], xmm0
      b9:      	vmovlpd	qword ptr [rdx + rax + 0x10], xmm1
      bf:      	add	rax, 0x20
      c3:      	dec	r8
      c6:      	jne	0x20 <dex_rotateSSE2_Quatd_independent+0x20>
      cc:      	vmovaps	xmm6, xmmword ptr [rsp]
      d1:      	add	rsp, 0x18
      d5:      	vzeroupper
      d8:      	ret

0000000000000000 <mag_rotateSSE2_Quatd_independent>:
       0:      	sub	rsp, 0x68
       4:      	vmovapd	xmmword ptr [rsp + 0x50], xmm11
       a:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
      10:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      16:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      1c:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      22:      	vmovapd	xmmword ptr [rsp], xmm6
      27:      	test	r8, r8
      2a:      	je	0x12a <mag_rotateSSE2_Quatd_independent+0x12a>
      30:      	cmp	r8, 0x4
      34:      	jb	0x5a <mag_rotateSSE2_Quatd_independent+0x5a>
      36:      	mov	rax, r8
      39:      	shl	rax, 0x6
      3d:      	add	rax, rcx
      40:      	cmp	rdx, rax
      43:      	jae	0x155 <mag_rotateSSE2_Quatd_independent+0x155>
      49:      	lea	rax, [r8 + 2*r8]
      4d:      	lea	rax, [rdx + 8*rax]
      51:      	cmp	rcx, rax
      54:      	jae	0x155 <mag_rotateSSE2_Quatd_independent+0x155>
      5a:      	xor	eax, eax
      5c:      	mov	r9, rax
      5f:      	shl	r9, 0x6
      63:      	add	rcx, r9
      66:      	add	rcx, 0x38
      6a:      	lea	r9, [rax + 2*rax]
      6e:      	lea	rdx, [rdx + 8*r9]
      72:      	add	rdx, 0x10
      76:      	sub	r8, rax
      79:      	nop	dword ptr [rax]
      80:      	vmovsd	xmm0, qword ptr [rcx - 0x28]
      85:      	vmovsd	xmm1, qword ptr [rcx - 0x18]
      8a:      	vmovupd	xmm2, xmmword ptr [rcx - 0x38]
      8f:      	vmovupd	xmm3, xmmword ptr [rcx - 0x10]
      94:      	vmovddup	xmm4, qword ptr [rcx - 0x38] # xmm4 = mem[0,0]
      99:      	vblendpd	xmm4, xmm4, xmm0, 0x1   # xmm4 = xmm0[0],xmm4[1]
      9f:      	vmulpd	xmm4, xmm4, xmm3
      a3:      	vshufpd	xmm5, xmm2, xmm0, 0x1   # xmm5 = xmm2[1],xmm0[0]
      a8:      	vmovddup	xmm6, qword ptr [rcx - 0x8] # xmm6 = mem[0,0]
      ad:      	vunpcklpd	xmm6, xmm6, xmm1 # xmm6 = xmm6[0],xmm1[0]
      b1:      	vmulpd	xmm5, xmm5, xmm6
      b5:      	vsubpd	xmm4, xmm4, xmm5
      b9:      	vmulsd	xmm5, xmm1, qword ptr [rcx - 0x30]
      be:      	vmulsd	xmm7, xmm2, xmm3
      c2:      	vsubsd	xmm5, xmm5, xmm7
      c6:      	vaddpd	xmm4, xmm4, xmm4
      ca:      	vaddsd	xmm5, xmm5, xmm5
      ce:      	vmovddup	xmm7, qword ptr [rcx]   # xmm7 = mem[0,0]
      d2:      	vmulpd	xmm8, xmm7, xmm4
      d6:      	vmulsd	xmm7, xmm7, xmm5
      da:      	vaddpd	xmm2, xmm8, xmm2
      de:      	vaddsd	xmm0, xmm0, xmm7
      e2:      	vunpcklpd	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0]
      e6:      	vmulpd	xmm7, xmm3, xmm7
      ea:      	vshufpd	xmm5, xmm4, xmm5, 0x1   # xmm5 = xmm4[1],xmm5[0]
      ef:      	vmulpd	xmm5, xmm6, xmm5
      f3:      	vsubpd	xmm5, xmm7, xmm5
      f7:      	vaddpd	xmm2, xmm2, xmm5
      fb:      	vshufpd	xmm5, xmm4, xmm4, 0x1   # xmm5 = xmm4[1,0]
     100:      	vmulsd	xmm1, xmm1, xmm5
     104:      	vmulsd	xmm3, xmm3, xmm4
     108:      	vsubsd	xmm1, xmm1, xmm3
     10c:      	vaddsd	xmm0, xmm0, xmm1
     110:      	vmovupd	xmmword ptr [rdx - 0x10], xmm2
     115:      	vmovsd	qword ptr [rdx], xmm0
     119:      	add	rcx, 0x40
     11d:      	add	rdx, 0x18
     121:      	dec	r8
     124:      	jne	0x80 <mag_rotateSSE2_Quatd_independent+0x80>
     12a:      	vmovaps	xmm6, xmmword ptr [rsp]
     12f:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     135:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     13b:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     141:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     147:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     14d:      	add	rsp, 0x68
     151:      	vzeroupper
     154:      	ret
     155:      	mov	rax, r8
     158:      	and	rax, -0x4
     15c:      	lea	r9, [rcx + 0xf8]
     163:      	mov	r10, rax
     166:      	mov	r11, rdx
     169:      	nop	dword ptr [rax]
     170:      	vmovsd	xmm0, qword ptr [r9 - 0x78]
     176:      	vmovhpd	xmm0, xmm0, qword ptr [r9 - 0x38] # xmm0 = xmm0[0],mem[0]
     17c:      	vmovsd	xmm1, qword ptr [r9 - 0xf8]
     185:      	vmovsd	xmm2, qword ptr [r9 - 0xf0]
     18e:      	vmovsd	xmm3, qword ptr [r9 - 0xe8]
     197:      	vmovhpd	xmm1, xmm1, qword ptr [r9 - 0xb8] # xmm1 = xmm1[0],mem[0]
     1a0:      	vmovsd	xmm5, qword ptr [r9 - 0xd8]
     1a9:      	vmovsd	xmm4, qword ptr [r9 - 0x70]
     1af:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x30] # xmm4 = xmm4[0],mem[0]
     1b5:      	vinsertf128	ymm0, ymm1, xmm0, 0x1
     1bb:      	vmovhpd	xmm1, xmm2, qword ptr [r9 - 0xb0] # xmm1 = xmm2[0],mem[0]
     1c4:      	vmovsd	xmm2, qword ptr [r9 - 0x68]
     1ca:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x28] # xmm2 = xmm2[0],mem[0]
     1d0:      	vmovhpd	xmm3, xmm3, qword ptr [r9 - 0xa8] # xmm3 = xmm3[0],mem[0]
     1d9:      	vinsertf128	ymm1, ymm1, xmm4, 0x1
     1df:      	vmovsd	xmm4, qword ptr [r9 - 0x50]
     1e5:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x10] # xmm4 = xmm4[0],mem[0]
     1eb:      	vinsertf128	ymm3, ymm3, xmm2, 0x1
     1f1:      	vmovsd	xmm2, qword ptr [r9 - 0xd0]
     1fa:      	vmovhpd	xmm2, xmm2, qword ptr [r9 - 0x90] # xmm2 = xmm2[0],mem[0]
     203:      	vinsertf128	ymm2, ymm2, xmm4, 0x1
     209:      	vmovsd	xmm4, qword ptr [r9 - 0x48]
     20f:      	vmovhpd	xmm4, xmm4, qword ptr [r9 - 0x8] # xmm4 = xmm4[0],mem[0]
     215:      	vmulpd	ymm6, ymm3, ymm2
     219:      	vmovsd	xmm7, qword ptr [r9 - 0xc8]
     222:      	vmovhpd	xmm7, xmm7, qword ptr [r9 - 0x88] # xmm7 = xmm7[0],mem[0]
     22b:      	vinsertf128	ymm4, ymm7, xmm4, 0x1
     231:      	vmulpd	ymm7, ymm1, ymm4
     235:      	vsubpd	ymm6, ymm6, ymm7
     239:      	vmovsd	xmm7, qword ptr [r9 - 0x58]
     23f:      	vmovhpd	xmm7, xmm7, qword ptr [r9 - 0x18] # xmm7 = xmm7[0],mem[0]
     245:      	vmovhpd	xmm5, xmm5, qword ptr [r9 - 0x98] # xmm5 = xmm5[0],mem[0]
     24e:      	vmulpd	ymm8, ymm0, ymm4
     252:      	vinsertf128	ymm5, ymm5, xmm7, 0x1
     258:      	vmulpd	ymm7, ymm3, ymm5
     25c:      	vsubpd	ymm7, ymm8, ymm7
     260:      	vmulpd	ymm8, ymm1, ymm5
     264:      	vmulpd	ymm9, ymm0, ymm2
     268:      	vsubpd	ymm8, ymm8, ymm9
     26d:      	vaddpd	ymm6, ymm6, ymm6
     271:      	vaddpd	ymm7, ymm7, ymm7
     275:      	vmovsd	xmm9, qword ptr [r9 - 0x40]
     27b:      	vmovhpd	xmm9, xmm9, qword ptr [r9] # xmm9 = xmm9[0],mem[0]
     280:      	vaddpd	ymm8, ymm8, ymm8
     285:      	vmovsd	xmm10, qword ptr [r9 - 0xc0]
     28e:      	vmovhpd	xmm10, xmm10, qword ptr [r9 - 0x80] # xmm10 = xmm10[0],mem[0]
     294:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
     29a:      	vmulpd	ymm10, ymm9, ymm8
     29f:      	vaddpd	ymm3, ymm10, ymm3
     2a3:      	vmulpd	ymm10, ymm5, ymm7
     2a7:      	vmulpd	ymm11, ymm2, ymm6
     2ab:      	vsubpd	ymm10, ymm10, ymm11
     2b0:      	vaddpd	ymm3, ymm10, ymm3
     2b4:      	vmulpd	ymm10, ymm9, ymm7
     2b8:      	vmulpd	ymm9, ymm9, ymm6
     2bc:      	vaddpd	ymm0, ymm9, ymm0
     2c0:      	vaddpd	ymm1, ymm10, ymm1
     2c4:      	vmulpd	ymm2, ymm8, ymm2
     2c8:      	vmulpd	ymm6, ymm4, ymm6
     2cc:      	vmulpd	ymm4, ymm4, ymm7
     2d0:      	vsubpd	ymm2, ymm2, ymm4
     2d4:      	vaddpd	ymm0, ymm0, ymm2
     2d8:      	vmulpd	ymm2, ymm8, ymm5
     2dc:      	vsubpd	ymm2, ymm6, ymm2
     2e0:      	vaddpd	ymm1, ymm1, ymm2
     2e4:      	vinsertf128	ymm2, ymm0, xmm3, 0x1
     2ea:      	vmovddup	xmm4, xmm1              # xmm4 = xmm1[0,0]
     2ee:      	vperm2f128	ymm4, ymm4, ymm0, 0x20 # ymm4 = ymm4[0,1],ymm0[0,1]
     2f4:      	vblendpd	ymm2, ymm2, ymm4, 0xa   # ymm2 = ymm2[0],ymm4[1],ymm2[2],ymm4[3]
     2fa:      	vperm2f128	ymm4, ymm0, ymm3, 0x31 # ymm4 = ymm0[2,3],ymm3[2,3]
     300:      	vshufpd	ymm5, ymm1, ymm1, 0x5   # ymm5 = ymm1[1,0,3,2]
     305:      	vperm2f128	ymm5, ymm3, ymm5, 0x31 # ymm5 = ymm3[2,3],ymm5[2,3]
     30b:      	vblendpd	ymm4, ymm5, ymm4, 0xa   # ymm4 = ymm5[0],ymm4[1],ymm5[2],ymm4[3]
     311:      	vshufpd	ymm1, ymm1, ymm1, 0x1   # ymm1 = ymm1[1,0,2,2]
     316:      	vblendpd	ymm0, ymm1, ymm0, 0x4   # ymm0 = ymm1[0,1],ymm0[2],ymm1[3]
     31c:      	vblendpd	ymm0, ymm0, ymm3, 0x2   # ymm0 = ymm0[0],ymm3[1],ymm0[2,3]
     322:      	vmovupd	ymmword ptr [r11 + 0x40], ymm4
     328:      	vmovupd	ymmword ptr [r11 + 0x20], ymm0
     32e:      	vmovupd	ymmword ptr [r11], ymm2
     333:      	add	r9, 0x100
     33a:      	add	r11, 0x60
     33e:      	add	r10, -0x4
     342:      	jne	0x170 <mag_rotateSSE2_Quatd_independent+0x170>
     348:      	cmp	r8, rax
     34b:      	je	0x12a <mag_rotateSSE2_Quatd_independent+0x12a>
     351:      	jmp	0x5c <mag_rotateSSE2_Quatd_independent+0x5c>

0000000000000000 <dex_rotateSSE2_Quatd_dependent>:
       0:      	sub	rsp, 0x28
       4:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	vmovapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0xe4 <dex_rotateSSE2_Quatd_dependent+0xe4>
      18:      	add	rcx, 0x38
      1c:      	vmovsd	xmm1, qword ptr [rip]   # 0x24 <dex_rotateSSE2_Quatd_dependent+0x24>
		0000000000000020:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      24:      	vmovsd	xmm0, qword ptr [rip]   # 0x2c <dex_rotateSSE2_Quatd_dependent+0x2c>
		0000000000000028:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      2c:      	nop	dword ptr [rax]
      30:      	vmovupd	xmm2, xmmword ptr [rcx - 0x30]
      35:      	vmulsd	xmm1, xmm1, xmm0
      39:      	vaddsd	xmm1, xmm1, qword ptr [rcx - 0x38]
      3e:      	vmovapd	xmm3, xmmword ptr [rcx - 0x18]
      43:      	vpermpd	ymm4, ymm2, 0xd0        # ymm4 = ymm2[0,0,1,3]
      49:      	vbroadcastsd	ymm5, qword ptr [rcx - 0x8]
      4f:      	vblendpd	ymm4, ymm4, ymm1, 0x1   # ymm4 = ymm1[0],ymm4[1,2,3]
      55:      	vblendpd	ymm3, ymm3, ymm5, 0x4   # ymm3 = ymm3[0,1],ymm5[2],ymm3[3]
      5b:      	vpermpd	ymm5, ymm3, 0x9         # ymm5 = ymm3[1,2,0,0]
      61:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
      67:      	vpermpd	ymm2, ymm3, 0x12        # ymm2 = ymm3[2,0,1,0]
      6d:      	vpermpd	ymm3, ymm4, 0xd2        # ymm3 = ymm4[2,0,1,3]
      73:      	vmulpd	ymm1, ymm1, ymm2
      77:      	vmulpd	ymm3, ymm3, ymm5
      7b:      	vsubpd	ymm1, ymm3, ymm1
      7f:      	vextractf128	xmm3, ymm1, 0x1
      85:      	vaddpd	xmm1, xmm1, xmm1
      89:      	vaddsd	xmm3, xmm3, xmm3
      8d:      	vmovddup	xmm6, qword ptr [rcx]   # xmm6 = mem[0,0]
      91:      	vmulsd	xmm7, xmm6, xmm3
      95:      	vmulpd	xmm6, xmm6, xmm1
      99:      	vbroadcastsd	ymm7, xmm7
      9e:      	vblendpd	ymm6, ymm6, ymm7, 0x4   # ymm6 = ymm6[0,1],ymm7[2],ymm6[3]
      a4:      	vaddpd	ymm4, ymm4, ymm6
      a8:      	vbroadcastsd	ymm3, xmm3
      ad:      	vblendpd	ymm1, ymm1, ymm3, 0x4   # ymm1 = ymm1[0,1],ymm3[2],ymm1[3]
      b3:      	vpermpd	ymm3, ymm1, 0xc9        # ymm3 = ymm1[1,2,0,3]
      b9:      	vpermpd	ymm1, ymm1, 0xd2        # ymm1 = ymm1[2,0,1,3]
      bf:      	vmulpd	ymm2, ymm2, ymm3
      c3:      	vmulpd	ymm1, ymm5, ymm1
      c7:      	vsubpd	ymm1, ymm1, ymm2
      cb:      	vaddpd	ymm1, ymm4, ymm1
      cf:      	add	rcx, 0x40
      d3:      	dec	r8
      d6:      	jne	0x30 <dex_rotateSSE2_Quatd_dependent+0x30>
      dc:      	vextractf128	xmm0, ymm1, 0x1
      e2:      	jmp	0xec <dex_rotateSSE2_Quatd_dependent+0xec>
      e4:      	vxorpd	xmm1, xmm1, xmm1
      e8:      	vxorpd	xmm0, xmm0, xmm0
      ec:      	vmovapd	xmmword ptr [rdx], xmm1
      f0:      	vmovsd	qword ptr [rdx + 0x10], xmm0
      f5:      	vmovaps	xmm6, xmmword ptr [rsp]
      fa:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     100:      	add	rsp, 0x28
     104:      	vzeroupper
     107:      	ret

0000000000000000 <mag_rotateSSE2_Quatd_dependent>:
       0:      	sub	rsp, 0x58
       4:      	vmovapd	xmmword ptr [rsp + 0x40], xmm10
       a:      	vmovapd	xmmword ptr [rsp + 0x30], xmm9
      10:      	vmovapd	xmmword ptr [rsp + 0x20], xmm8
      16:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
      1c:      	vmovapd	xmmword ptr [rsp], xmm6
      21:      	test	r8, r8
      24:      	je	0xf1 <mag_rotateSSE2_Quatd_dependent+0xf1>
      2a:      	add	rcx, 0x38
      2e:      	vmovsd	xmm2, qword ptr [rip]   # 0x36 <mag_rotateSSE2_Quatd_dependent+0x36>
		0000000000000032:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      36:      	vmovsd	xmm0, qword ptr [rip]   # 0x3e <mag_rotateSSE2_Quatd_dependent+0x3e>
		000000000000003a:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      3e:      	nop
      40:      	vmovsd	xmm8, qword ptr [rcx - 0x8]
      45:      	vmovsd	xmm4, qword ptr [rcx]
      49:      	vmulsd	xmm1, xmm2, xmm0
      4d:      	vaddsd	xmm2, xmm1, qword ptr [rcx - 0x38]
      52:      	vmovupd	xmm1, xmmword ptr [rcx - 0x30]
      57:      	vmovupd	xmm3, xmmword ptr [rcx - 0x18]
      5c:      	vmovsd	xmm9, qword ptr [rcx - 0x10]
      61:      	vmulsd	xmm5, xmm9, qword ptr [rcx - 0x28]
      66:      	vmulsd	xmm6, xmm8, xmm1
      6a:      	vsubsd	xmm6, xmm5, xmm6
      6e:      	vmovddup	xmm5, qword ptr [rcx - 0x30] # xmm5 = mem[0,0]
      73:      	vblendpd	xmm7, xmm5, xmm2, 0x1   # xmm7 = xmm2[0],xmm5[1]
      79:      	vmovddup	xmm5, qword ptr [rcx - 0x18] # xmm5 = mem[0,0]
      7e:      	vblendpd	xmm5, xmm5, xmm8, 0x1   # xmm5 = xmm8[0],xmm5[1]
      84:      	vmulpd	xmm7, xmm7, xmm5
      88:      	vshufpd	xmm10, xmm1, xmm2, 0x1  # xmm10 = xmm1[1],xmm2[0]
      8d:      	vmulpd	xmm10, xmm10, xmm3
      91:      	vsubpd	xmm7, xmm7, xmm10
      96:      	vaddsd	xmm6, xmm6, xmm6
      9a:      	vaddpd	xmm7, xmm7, xmm7
      9e:      	vmulsd	xmm10, xmm4, xmm6
      a2:      	vaddsd	xmm2, xmm10, xmm2
      a6:      	vshufpd	xmm10, xmm7, xmm7, 0x1  # xmm10 = xmm7[1,0]
      ab:      	vmulsd	xmm9, xmm9, xmm10
      b0:      	vmulsd	xmm8, xmm8, xmm7
      b4:      	vsubsd	xmm8, xmm9, xmm8
      b9:      	vaddsd	xmm2, xmm8, xmm2
      bd:      	add	rcx, 0x40
      c1:      	dec	r8
      c4:      	jne	0x40 <mag_rotateSSE2_Quatd_dependent+0x40>
      ca:      	vmovddup	xmm0, xmm4              # xmm0 = xmm4[0,0]
      ce:      	vmulpd	xmm0, xmm0, xmm7
      d2:      	vunpcklpd	xmm4, xmm6, xmm7 # xmm4 = xmm6[0],xmm7[0]
      d6:      	vmulpd	xmm4, xmm5, xmm4
      da:      	vshufpd	xmm5, xmm7, xmm6, 0x1   # xmm5 = xmm7[1],xmm6[0]
      df:      	vmulpd	xmm3, xmm3, xmm5
      e3:      	vsubpd	xmm3, xmm4, xmm3
      e7:      	vaddpd	xmm0, xmm1, xmm0
      eb:      	vaddpd	xmm0, xmm0, xmm3
      ef:      	jmp	0xf9 <mag_rotateSSE2_Quatd_dependent+0xf9>
      f1:      	vxorpd	xmm0, xmm0, xmm0
      f5:      	vxorpd	xmm2, xmm2, xmm2
      f9:      	vmovsd	qword ptr [rdx], xmm2
      fd:      	vmovupd	xmmword ptr [rdx + 0x8], xmm0
     102:      	vmovaps	xmm6, xmmword ptr [rsp]
     107:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     10d:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     113:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     119:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     11f:      	add	rsp, 0x58
     123:      	ret

0000000000000000 <dex_rotate_Quatf8_independent>:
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
      39:      	je	0x145 <dex_rotate_Quatf8_independent+0x145>
      3f:      	add	rcx, 0xe0
      46:      	add	rdx, 0x40
      4a:      	vxorps	xmm0, xmm0, xmm0
      4e:      	vbroadcastss	ymm1, dword ptr [rip] # 0x57 <dex_rotate_Quatf8_independent+0x57>
		0000000000000053:  IMAGE_REL_AMD64_REL32	__real@bf800000
      57:      	nop	word ptr [rax + rax]
      60:      	vmovaps	ymm2, ymmword ptr [rcx - 0x20]
      65:      	vmovaps	ymm3, ymmword ptr [rcx - 0x40]
      6a:      	vmovaps	ymm4, ymmword ptr [rcx - 0xe0]
      72:      	vmovaps	ymm5, ymmword ptr [rcx - 0xc0]
      7a:      	vmovaps	ymm6, ymmword ptr [rcx - 0xa0]
      82:      	vmovaps	ymm7, ymmword ptr [rcx - 0x60]
      87:      	vmulps	ymm8, ymm0, ymmword ptr [rcx - 0x80]
      8c:      	vmulps	ymm9, ymm2, ymm6
      90:      	vmulps	ymm10, ymm3, ymm5
      94:      	vmulps	ymm11, ymm7, ymm4
      98:      	vaddps	ymm10, ymm11, ymm10
      9d:      	vaddps	ymm9, ymm10, ymm9
      a2:      	vaddps	ymm8, ymm9, ymm8
      a7:      	vaddps	ymm8, ymm8, ymm8
      ac:      	vmulps	ymm9, ymm8, ymm7
      b0:      	vmulps	ymm10, ymm8, ymm3
      b4:      	vmulps	ymm8, ymm8, ymm2
      b8:      	vmovaps	ymm11, ymmword ptr [rcx]
      bc:      	vaddps	ymm12, ymm11, ymm11
      c1:      	vmulps	ymm11, ymm11, ymm12
      c6:      	vaddps	ymm11, ymm11, ymm1
      ca:      	vmulps	ymm13, ymm11, ymm4
      ce:      	vaddps	ymm9, ymm9, ymm13
      d3:      	vmulps	ymm13, ymm11, ymm5
      d7:      	vaddps	ymm10, ymm10, ymm13
      dc:      	vmulps	ymm11, ymm11, ymm6
      e0:      	vaddps	ymm8, ymm8, ymm11
      e5:      	vmulps	ymm11, ymm2, ymm5
      e9:      	vmulps	ymm13, ymm3, ymm6
      ed:      	vsubps	ymm11, ymm13, ymm11
      f2:      	vmulps	ymm6, ymm7, ymm6
      f6:      	vmulps	ymm2, ymm2, ymm4
      fa:      	vsubps	ymm2, ymm2, ymm6
      fe:      	vmulps	ymm3, ymm3, ymm4
     102:      	vmulps	ymm4, ymm7, ymm5
     106:      	vsubps	ymm3, ymm4, ymm3
     10a:      	vmulps	ymm4, ymm11, ymm12
     10f:      	vaddps	ymm4, ymm9, ymm4
     113:      	vmulps	ymm2, ymm12, ymm2
     117:      	vaddps	ymm2, ymm10, ymm2
     11b:      	vmulps	ymm3, ymm12, ymm3
     11f:      	vaddps	ymm3, ymm8, ymm3
     123:      	vmovaps	ymmword ptr [rdx - 0x40], ymm4
     128:      	vmovaps	ymmword ptr [rdx - 0x20], ymm2
     12d:      	vmovaps	ymmword ptr [rdx], ymm3
     131:      	add	rcx, 0x100
     138:      	add	rdx, 0x60
     13c:      	dec	r8
     13f:      	jne	0x60 <dex_rotate_Quatf8_independent+0x60>
     145:      	vmovaps	xmm6, xmmword ptr [rsp]
     14a:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     150:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     156:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     15c:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     162:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     168:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     16e:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     174:      	add	rsp, 0x88
     17b:      	vzeroupper
     17e:      	ret

0000000000000000 <mag_rotate_Quatf8_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbp
       b:      	push	rbx
       c:      	sub	rsp, 0x138
      13:      	vmovaps	xmmword ptr [rsp + 0x120], xmm14
      1c:      	vmovaps	xmmword ptr [rsp + 0x110], xmm13
      25:      	vmovaps	xmmword ptr [rsp + 0x100], xmm12
      2e:      	vmovaps	xmmword ptr [rsp + 0xf0], xmm11
      37:      	vmovaps	xmmword ptr [rsp + 0xe0], xmm10
      40:      	vmovaps	xmmword ptr [rsp + 0xd0], xmm9
      49:      	vmovaps	xmmword ptr [rsp + 0xc0], xmm8
      52:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm7
      5b:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm6
      64:      	test	r8, r8
      67:      	je	0x66d <mag_rotate_Quatf8_independent+0x66d>
      6d:      	cmp	r8, 0x8
      71:      	jb	0x9a <mag_rotate_Quatf8_independent+0x9a>
      73:      	mov	rax, r8
      76:      	shl	rax, 0x8
      7a:      	add	rax, rcx
      7d:      	cmp	rdx, rax
      80:      	jae	0x6d5 <mag_rotate_Quatf8_independent+0x6d5>
      86:      	lea	rax, [r8 + 2*r8]
      8a:      	shl	rax, 0x5
      8e:      	add	rax, rdx
      91:      	cmp	rcx, rax
      94:      	jae	0x6d5 <mag_rotate_Quatf8_independent+0x6d5>
      9a:      	mov	qword ptr [rsp + 0x48], 0x0
      a3:      	mov	r9, qword ptr [rsp + 0x48]
      a8:      	mov	rax, r9
      ab:      	shl	rax, 0x8
      af:      	add	rax, rcx
      b2:      	add	rax, 0xfc
      b8:      	lea	rcx, [r9 + 2*r9]
      bc:      	shl	rcx, 0x5
      c0:      	add	rcx, rdx
      c3:      	add	rcx, 0x5c
      c7:      	sub	r8, r9
      ca:      	nop	word ptr [rax + rax]
      d0:      	vmovss	xmm2, dword ptr [rax - 0xf4]
      d8:      	vmovsd	xmm3, qword ptr [rax - 0xfc]
      e0:      	vmovss	xmm0, dword ptr [rax - 0x7c]
      e5:      	vmovsd	xmm1, qword ptr [rax - 0x78]
      ea:      	vbroadcastss	xmm4, xmm3
      ef:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
      f5:      	vmulps	xmm5, xmm4, xmm1
      f9:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
      ff:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     103:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     109:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     10e:      	vmulps	xmm4, xmm4, xmm6
     112:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     116:      	vmulss	xmm7, xmm7, xmm0
     11a:      	vsubps	xmm4, xmm5, xmm4
     11e:      	vmulss	xmm5, xmm3, xmm1
     122:      	vsubss	xmm5, xmm7, xmm5
     126:      	vaddss	xmm5, xmm5, xmm5
     12a:      	vaddps	xmm4, xmm4, xmm4
     12e:      	vbroadcastss	xmm7, dword ptr [rax - 0x70]
     134:      	vmulps	xmm8, xmm7, xmm4
     138:      	vmulss	xmm7, xmm7, xmm5
     13c:      	vaddss	xmm2, xmm2, xmm7
     140:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     144:      	vmulps	xmm7, xmm1, xmm7
     148:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     14e:      	vaddps	xmm3, xmm8, xmm3
     152:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     157:      	vmulps	xmm5, xmm6, xmm5
     15b:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     15f:      	vsubps	xmm5, xmm7, xmm5
     163:      	vmulss	xmm0, xmm0, xmm6
     167:      	vmulss	xmm1, xmm1, xmm4
     16b:      	vsubss	xmm0, xmm0, xmm1
     16f:      	vaddps	xmm1, xmm3, xmm5
     173:      	vaddss	xmm0, xmm2, xmm0
     177:      	vmovlps	qword ptr [rcx - 0x5c], xmm1
     17c:      	vmovss	dword ptr [rcx - 0x54], xmm0
     181:      	vmovss	xmm2, dword ptr [rax - 0xe4]
     189:      	vmovss	xmm0, dword ptr [rax - 0x6c]
     18e:      	vmovsd	xmm3, qword ptr [rax - 0xec]
     196:      	vmovsd	xmm1, qword ptr [rax - 0x68]
     19b:      	vbroadcastss	xmm4, xmm3
     1a0:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     1a6:      	vmulps	xmm5, xmm4, xmm1
     1aa:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     1b0:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     1b5:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     1b9:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     1bf:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     1c3:      	vmulps	xmm4, xmm4, xmm6
     1c7:      	vmulss	xmm7, xmm7, xmm0
     1cb:      	vmulss	xmm8, xmm3, xmm1
     1cf:      	vsubss	xmm7, xmm7, xmm8
     1d4:      	vsubps	xmm4, xmm5, xmm4
     1d8:      	vaddps	xmm4, xmm4, xmm4
     1dc:      	vaddss	xmm5, xmm7, xmm7
     1e0:      	vbroadcastss	xmm7, dword ptr [rax - 0x60]
     1e6:      	vmulps	xmm8, xmm7, xmm4
     1ea:      	vmulss	xmm7, xmm7, xmm5
     1ee:      	vunpcklps	xmm9, xmm5, xmm4 # xmm9 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     1f2:      	vmulps	xmm9, xmm9, xmm1
     1f6:      	vaddss	xmm2, xmm2, xmm7
     1fa:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     200:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     205:      	vmulps	xmm5, xmm6, xmm5
     209:      	vaddps	xmm3, xmm8, xmm3
     20d:      	vsubps	xmm5, xmm9, xmm5
     211:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     215:      	vmulss	xmm0, xmm0, xmm6
     219:      	vaddps	xmm3, xmm3, xmm5
     21d:      	vmulss	xmm1, xmm1, xmm4
     221:      	vsubss	xmm0, xmm0, xmm1
     225:      	vaddss	xmm0, xmm2, xmm0
     229:      	vmovlps	qword ptr [rcx - 0x50], xmm3
     22e:      	vmovss	dword ptr [rcx - 0x48], xmm0
     233:      	vmovss	xmm2, dword ptr [rax - 0xd4]
     23b:      	vmovsd	xmm3, qword ptr [rax - 0xdc]
     243:      	vmovss	xmm0, dword ptr [rax - 0x5c]
     248:      	vmovsd	xmm1, qword ptr [rax - 0x58]
     24d:      	vbroadcastss	xmm4, xmm3
     252:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     258:      	vmulps	xmm5, xmm4, xmm1
     25c:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     262:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     266:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     26c:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     271:      	vmulps	xmm4, xmm4, xmm6
     275:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     279:      	vmulss	xmm7, xmm7, xmm0
     27d:      	vsubps	xmm4, xmm5, xmm4
     281:      	vmulss	xmm5, xmm3, xmm1
     285:      	vsubss	xmm5, xmm7, xmm5
     289:      	vaddss	xmm5, xmm5, xmm5
     28d:      	vaddps	xmm4, xmm4, xmm4
     291:      	vbroadcastss	xmm7, dword ptr [rax - 0x50]
     297:      	vmulps	xmm8, xmm7, xmm4
     29b:      	vmulss	xmm7, xmm7, xmm5
     29f:      	vaddss	xmm2, xmm2, xmm7
     2a3:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     2a7:      	vmulps	xmm7, xmm1, xmm7
     2ab:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     2b1:      	vaddps	xmm3, xmm8, xmm3
     2b5:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     2ba:      	vmulps	xmm5, xmm6, xmm5
     2be:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     2c2:      	vsubps	xmm5, xmm7, xmm5
     2c6:      	vmulss	xmm0, xmm0, xmm6
     2ca:      	vmulss	xmm1, xmm1, xmm4
     2ce:      	vsubss	xmm0, xmm0, xmm1
     2d2:      	vaddps	xmm1, xmm3, xmm5
     2d6:      	vaddss	xmm0, xmm2, xmm0
     2da:      	vmovlps	qword ptr [rcx - 0x44], xmm1
     2df:      	vmovss	dword ptr [rcx - 0x3c], xmm0
     2e4:      	vmovss	xmm2, dword ptr [rax - 0xc4]
     2ec:      	vmovss	xmm0, dword ptr [rax - 0x4c]
     2f1:      	vmovsd	xmm3, qword ptr [rax - 0xcc]
     2f9:      	vmovsd	xmm1, qword ptr [rax - 0x48]
     2fe:      	vbroadcastss	xmm4, xmm3
     303:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     309:      	vmulps	xmm5, xmm4, xmm1
     30d:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     313:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     318:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     31c:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     322:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     326:      	vmulps	xmm4, xmm4, xmm6
     32a:      	vmulss	xmm7, xmm7, xmm0
     32e:      	vmulss	xmm8, xmm3, xmm1
     332:      	vsubss	xmm7, xmm7, xmm8
     337:      	vsubps	xmm4, xmm5, xmm4
     33b:      	vaddps	xmm4, xmm4, xmm4
     33f:      	vaddss	xmm5, xmm7, xmm7
     343:      	vbroadcastss	xmm7, dword ptr [rax - 0x40]
     349:      	vmulps	xmm8, xmm7, xmm4
     34d:      	vmulss	xmm7, xmm7, xmm5
     351:      	vunpcklps	xmm9, xmm5, xmm4 # xmm9 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     355:      	vmulps	xmm9, xmm9, xmm1
     359:      	vaddss	xmm2, xmm2, xmm7
     35d:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     363:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     368:      	vmulps	xmm5, xmm6, xmm5
     36c:      	vaddps	xmm3, xmm8, xmm3
     370:      	vsubps	xmm5, xmm9, xmm5
     374:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     378:      	vmulss	xmm0, xmm0, xmm6
     37c:      	vaddps	xmm3, xmm3, xmm5
     380:      	vmulss	xmm1, xmm1, xmm4
     384:      	vsubss	xmm0, xmm0, xmm1
     388:      	vaddss	xmm0, xmm2, xmm0
     38c:      	vmovlps	qword ptr [rcx - 0x38], xmm3
     391:      	vmovss	dword ptr [rcx - 0x30], xmm0
     396:      	vmovss	xmm2, dword ptr [rax - 0xb4]
     39e:      	vmovsd	xmm3, qword ptr [rax - 0xbc]
     3a6:      	vmovss	xmm0, dword ptr [rax - 0x3c]
     3ab:      	vmovsd	xmm1, qword ptr [rax - 0x38]
     3b0:      	vbroadcastss	xmm4, xmm3
     3b5:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     3bb:      	vmulps	xmm5, xmm4, xmm1
     3bf:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     3c5:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     3c9:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     3cf:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     3d4:      	vmulps	xmm4, xmm4, xmm6
     3d8:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     3dc:      	vmulss	xmm7, xmm7, xmm0
     3e0:      	vsubps	xmm4, xmm5, xmm4
     3e4:      	vmulss	xmm5, xmm3, xmm1
     3e8:      	vsubss	xmm5, xmm7, xmm5
     3ec:      	vaddss	xmm5, xmm5, xmm5
     3f0:      	vaddps	xmm4, xmm4, xmm4
     3f4:      	vbroadcastss	xmm7, dword ptr [rax - 0x30]
     3fa:      	vmulps	xmm8, xmm7, xmm4
     3fe:      	vmulss	xmm7, xmm7, xmm5
     402:      	vaddss	xmm2, xmm2, xmm7
     406:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     40a:      	vmulps	xmm7, xmm1, xmm7
     40e:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     414:      	vaddps	xmm3, xmm8, xmm3
     418:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     41d:      	vmulps	xmm5, xmm6, xmm5
     421:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     425:      	vsubps	xmm5, xmm7, xmm5
     429:      	vmulss	xmm0, xmm0, xmm6
     42d:      	vmulss	xmm1, xmm1, xmm4
     431:      	vsubss	xmm0, xmm0, xmm1
     435:      	vaddps	xmm1, xmm3, xmm5
     439:      	vaddss	xmm0, xmm2, xmm0
     43d:      	vmovlps	qword ptr [rcx - 0x2c], xmm1
     442:      	vmovss	dword ptr [rcx - 0x24], xmm0
     447:      	vmovss	xmm2, dword ptr [rax - 0xa4]
     44f:      	vmovss	xmm0, dword ptr [rax - 0x2c]
     454:      	vmovsd	xmm3, qword ptr [rax - 0xac]
     45c:      	vmovsd	xmm1, qword ptr [rax - 0x28]
     461:      	vbroadcastss	xmm4, xmm3
     466:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     46c:      	vmulps	xmm5, xmm4, xmm1
     470:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     476:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     47b:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     47f:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     485:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     489:      	vmulps	xmm4, xmm4, xmm6
     48d:      	vmulss	xmm7, xmm7, xmm0
     491:      	vmulss	xmm8, xmm3, xmm1
     495:      	vsubss	xmm7, xmm7, xmm8
     49a:      	vsubps	xmm4, xmm5, xmm4
     49e:      	vaddps	xmm4, xmm4, xmm4
     4a2:      	vaddss	xmm5, xmm7, xmm7
     4a6:      	vbroadcastss	xmm7, dword ptr [rax - 0x20]
     4ac:      	vmulps	xmm8, xmm7, xmm4
     4b0:      	vmulss	xmm7, xmm7, xmm5
     4b4:      	vunpcklps	xmm9, xmm5, xmm4 # xmm9 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     4b8:      	vmulps	xmm9, xmm9, xmm1
     4bc:      	vaddss	xmm2, xmm2, xmm7
     4c0:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     4c6:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     4cb:      	vmulps	xmm5, xmm6, xmm5
     4cf:      	vaddps	xmm3, xmm8, xmm3
     4d3:      	vsubps	xmm5, xmm9, xmm5
     4d7:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     4db:      	vmulss	xmm0, xmm0, xmm6
     4df:      	vaddps	xmm3, xmm3, xmm5
     4e3:      	vmulss	xmm1, xmm1, xmm4
     4e7:      	vsubss	xmm0, xmm0, xmm1
     4eb:      	vaddss	xmm0, xmm2, xmm0
     4ef:      	vmovlps	qword ptr [rcx - 0x20], xmm3
     4f4:      	vmovss	dword ptr [rcx - 0x18], xmm0
     4f9:      	vmovss	xmm2, dword ptr [rax - 0x94]
     501:      	vmovsd	xmm3, qword ptr [rax - 0x9c]
     509:      	vmovss	xmm0, dword ptr [rax - 0x1c]
     50e:      	vmovsd	xmm1, qword ptr [rax - 0x18]
     513:      	vbroadcastss	xmm4, xmm3
     518:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     51e:      	vmulps	xmm5, xmm4, xmm1
     522:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     528:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     52c:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     532:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     537:      	vmulps	xmm4, xmm4, xmm6
     53b:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     53f:      	vmulss	xmm7, xmm7, xmm0
     543:      	vsubps	xmm4, xmm5, xmm4
     547:      	vmulss	xmm5, xmm3, xmm1
     54b:      	vsubss	xmm5, xmm7, xmm5
     54f:      	vaddss	xmm5, xmm5, xmm5
     553:      	vaddps	xmm4, xmm4, xmm4
     557:      	vbroadcastss	xmm7, dword ptr [rax - 0x10]
     55d:      	vmulps	xmm8, xmm7, xmm4
     561:      	vmulss	xmm7, xmm7, xmm5
     565:      	vaddss	xmm2, xmm2, xmm7
     569:      	vunpcklps	xmm7, xmm5, xmm4 # xmm7 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     56d:      	vmulps	xmm7, xmm1, xmm7
     571:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     577:      	vaddps	xmm3, xmm8, xmm3
     57b:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     580:      	vmulps	xmm5, xmm6, xmm5
     584:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     588:      	vsubps	xmm5, xmm7, xmm5
     58c:      	vmulss	xmm0, xmm0, xmm6
     590:      	vmulss	xmm1, xmm1, xmm4
     594:      	vsubss	xmm0, xmm0, xmm1
     598:      	vaddps	xmm1, xmm3, xmm5
     59c:      	vaddss	xmm0, xmm2, xmm0
     5a0:      	vmovlps	qword ptr [rcx - 0x14], xmm1
     5a5:      	vmovss	dword ptr [rcx - 0xc], xmm0
     5aa:      	vmovss	xmm2, dword ptr [rax - 0x84]
     5b2:      	vmovss	xmm0, dword ptr [rax - 0xc]
     5b7:      	vmovsd	xmm3, qword ptr [rax - 0x8c]
     5bf:      	vmovsd	xmm1, qword ptr [rax - 0x8]
     5c4:      	vbroadcastss	xmm4, xmm3
     5c9:      	vblendps	xmm4, xmm4, xmm2, 0x1   # xmm4 = xmm2[0],xmm4[1,2,3]
     5cf:      	vmulps	xmm5, xmm4, xmm1
     5d3:      	vinsertps	xmm4, xmm4, xmm3, 0x50 # xmm4 = xmm4[0],xmm3[1],xmm4[2,3]
     5d9:      	vshufps	xmm4, xmm4, xmm4, 0xe1  # xmm4 = xmm4[1,0,2,3]
     5de:      	vmovshdup	xmm6, xmm1      # xmm6 = xmm1[1,1,3,3]
     5e2:      	vinsertps	xmm6, xmm6, xmm0, 0x10 # xmm6 = xmm6[0],xmm0[0],xmm6[2,3]
     5e8:      	vmovshdup	xmm7, xmm3      # xmm7 = xmm3[1,1,3,3]
     5ec:      	vmulps	xmm4, xmm4, xmm6
     5f0:      	vmulss	xmm7, xmm7, xmm0
     5f4:      	vmulss	xmm8, xmm3, xmm1
     5f8:      	vsubss	xmm7, xmm7, xmm8
     5fd:      	vsubps	xmm4, xmm5, xmm4
     601:      	vaddps	xmm4, xmm4, xmm4
     605:      	vaddss	xmm5, xmm7, xmm7
     609:      	vbroadcastss	xmm7, dword ptr [rax]
     60e:      	vmulps	xmm8, xmm7, xmm4
     612:      	vmulss	xmm7, xmm7, xmm5
     616:      	vunpcklps	xmm9, xmm5, xmm4 # xmm9 = xmm5[0],xmm4[0],xmm5[1],xmm4[1]
     61a:      	vmulps	xmm9, xmm9, xmm1
     61e:      	vaddss	xmm2, xmm2, xmm7
     622:      	vblendps	xmm5, xmm5, xmm4, 0x2   # xmm5 = xmm5[0],xmm4[1],xmm5[2,3]
     628:      	vshufps	xmm5, xmm5, xmm5, 0xe1  # xmm5 = xmm5[1,0,2,3]
     62d:      	vmulps	xmm5, xmm6, xmm5
     631:      	vaddps	xmm3, xmm8, xmm3
     635:      	vsubps	xmm5, xmm9, xmm5
     639:      	vmovshdup	xmm6, xmm4      # xmm6 = xmm4[1,1,3,3]
     63d:      	vmulss	xmm0, xmm0, xmm6
     641:      	vaddps	xmm3, xmm3, xmm5
     645:      	vmulss	xmm1, xmm1, xmm4
     649:      	vsubss	xmm0, xmm0, xmm1
     64d:      	vaddss	xmm0, xmm2, xmm0
     651:      	vmovlps	qword ptr [rcx - 0x8], xmm3
     656:      	vmovss	dword ptr [rcx], xmm0
     65a:      	add	rax, 0x100
     660:      	add	rcx, 0x60
     664:      	dec	r8
     667:      	jne	0xd0 <mag_rotate_Quatf8_independent+0xd0>
     66d:      	vmovaps	xmm6, xmmword ptr [rsp + 0xa0]
     676:      	vmovaps	xmm7, xmmword ptr [rsp + 0xb0]
     67f:      	vmovaps	xmm8, xmmword ptr [rsp + 0xc0]
     688:      	vmovaps	xmm9, xmmword ptr [rsp + 0xd0]
     691:      	vmovaps	xmm10, xmmword ptr [rsp + 0xe0]
     69a:      	vmovaps	xmm11, xmmword ptr [rsp + 0xf0]
     6a3:      	vmovaps	xmm12, xmmword ptr [rsp + 0x100]
     6ac:      	vmovaps	xmm13, xmmword ptr [rsp + 0x110]
     6b5:      	vmovaps	xmm14, xmmword ptr [rsp + 0x120]
     6be:      	add	rsp, 0x138
     6c5:      	pop	rbx
     6c6:      	pop	rbp
     6c7:      	pop	rdi
     6c8:      	pop	rsi
     6c9:      	pop	r12
     6cb:      	pop	r13
     6cd:      	pop	r14
     6cf:      	pop	r15
     6d1:      	vzeroupper
     6d4:      	ret
     6d5:      	mov	qword ptr [rsp + 0x88], r8
     6dd:      	and	r8, -0x8
     6e1:      	mov	qword ptr [rsp + 0x48], r8
     6e6:      	xor	r13d, r13d
     6e9:      	nop	dword ptr [rax]
     6f0:      	mov	qword ptr [rsp + 0x18], r13
     6f5:      	mov	rbx, r13
     6f8:      	or	rbx, 0x1
     6fc:      	mov	rsi, qword ptr [rsp + 0x18]
     701:      	or	r13, 0x2
     705:      	or	rsi, 0x3
     709:      	mov	rbp, qword ptr [rsp + 0x18]
     70e:      	mov	rax, qword ptr [rsp + 0x18]
     713:      	or	rbp, 0x4
     717:      	or	rax, 0x5
     71b:      	mov	r8, qword ptr [rsp + 0x18]
     720:      	mov	r12, qword ptr [rsp + 0x18]
     725:      	or	r8, 0x6
     729:      	or	r12, 0x7
     72d:      	mov	r11, qword ptr [rsp + 0x18]
     732:      	shl	r11, 0x8
     736:      	lea	r10, [rsi + 2*rsi]
     73a:      	lea	r9, [2*rbp]
     742:      	add	r9, rbp
     745:      	shl	rsi, 0x8
     749:      	shl	rbp, 0x8
     74d:      	lea	rdi, [rax + 2*rax]
     751:      	mov	r15, rax
     754:      	shl	r15, 0x8
     758:      	lea	rax, [r8 + 2*r8]
     75c:      	mov	qword ptr [rsp + 0x8], rax
     761:      	lea	rax, [r12 + 2*r12]
     765:      	mov	qword ptr [rsp + 0x10], rax
     76a:      	shl	r8, 0x8
     76e:      	mov	r14, qword ptr [rsp + 0x18]
     773:      	lea	rax, [r14 + 2*r14]
     777:      	shl	rax, 0x5
     77b:      	shl	r12, 0x8
     77f:      	lea	r14, [rbx + 2*rbx]
     783:      	shl	rbx, 0x8
     787:      	shl	r14, 0x5
     78b:      	mov	qword ptr [rsp + 0x50], r14
     790:      	lea	r14, [2*r13]
     798:      	add	r14, r13
     79b:      	shl	r13, 0x8
     79f:      	shl	r14, 0x5
     7a3:      	shl	r10, 0x5
     7a7:      	mov	qword ptr [rsp + 0x98], r10
     7af:      	shl	r9, 0x5
     7b3:      	mov	qword ptr [rsp + 0x20], r9
     7b8:      	vmovss	xmm0, dword ptr [rcx + rbp]
     7bd:      	vmovss	xmm1, dword ptr [rcx + rbp + 0x4]
     7c3:      	vmovss	xmm2, dword ptr [rcx + r11]
     7c9:      	vmovss	xmm3, dword ptr [rcx + rbp + 0x8]
     7cf:      	vmovss	xmm4, dword ptr [rcx + r11 + 0x4]
     7d6:      	vmovss	xmm5, dword ptr [rcx + r11 + 0x8]
     7dd:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r15], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     7e4:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbx], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     7eb:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     7f2:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rbx + 0x4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     7fa:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r15 + 0x4], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     802:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x4], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     80a:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x8], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     812:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbx + 0x8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     81a:      	vinsertps	xmm6, xmm0, dword ptr [rcx + r8], 0x20 # xmm6 = xmm0[0,1],mem[0],xmm0[3]
     821:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     829:      	vinsertps	xmm0, xmm2, dword ptr [rcx + rsi], 0x30 # xmm0 = xmm2[0,1,2],mem[0]
     830:      	shl	rdi, 0x5
     834:      	mov	qword ptr [rsp + 0x58], rdi
     839:      	vmovss	xmm2, dword ptr [rcx + rbp + 0x84]
     842:      	vinsertps	xmm7, xmm1, dword ptr [rcx + r8 + 0x4], 0x20 # xmm7 = xmm1[0,1],mem[0],xmm1[3]
     84a:      	vinsertps	xmm8, xmm2, dword ptr [rcx + r15 + 0x84], 0x10 # xmm8 = xmm2[0],mem[0],xmm2[2,3]
     855:      	vinsertps	xmm1, xmm4, dword ptr [rcx + rsi + 0x4], 0x30 # xmm1 = xmm4[0,1,2],mem[0]
     85d:      	mov	rdi, qword ptr [rsp + 0x8]
     862:      	shl	rdi, 0x5
     866:      	vmovss	xmm2, dword ptr [rcx + r11 + 0x84]
     870:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r8 + 0x8], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     878:      	vinsertps	xmm4, xmm2, dword ptr [rcx + rbx + 0x84], 0x10 # xmm4 = xmm2[0],mem[0],xmm2[2,3]
     883:      	vinsertps	xmm2, xmm5, dword ptr [rcx + rsi + 0x8], 0x30 # xmm2 = xmm5[0,1,2],mem[0]
     88b:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x84], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     896:      	vinsertps	xmm5, xmm8, dword ptr [rcx + r8 + 0x84], 0x20 # xmm5 = xmm8[0,1],mem[0],xmm8[3]
     8a1:      	mov	r9, qword ptr [rsp + 0x10]
     8a6:      	shl	r9, 0x5
     8aa:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x88]
     8b3:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rsi + 0x84], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     8be:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x88], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     8c9:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r8 + 0x88], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     8d4:      	vmovss	xmm9, dword ptr [rcx + rbp + 0x80]
     8dd:      	vmovss	xmm10, dword ptr [rcx + r11 + 0x88]
     8e7:      	mov	r10, r12
     8ea:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r12], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
     8f1:      	vinsertps	xmm10, xmm10, dword ptr [rcx + rbx + 0x88], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
     8fc:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r12 + 0x4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     904:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r13 + 0x88], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
     90f:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0x8], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     917:      	vinsertps	xmm10, xmm10, dword ptr [rcx + rsi + 0x88], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
     922:      	mov	r12, rsi
     925:      	vinsertps	xmm11, xmm5, dword ptr [rcx + r10 + 0x84], 0x30 # xmm11 = xmm5[0,1,2],mem[0]
     930:      	mov	rsi, r10
     933:      	vinsertps	xmm5, xmm9, dword ptr [rcx + r15 + 0x80], 0x10 # xmm5 = xmm9[0],mem[0],xmm9[2,3]
     93e:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r10 + 0x88], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     949:      	vmovss	xmm9, dword ptr [rcx + r11 + 0x80]
     953:      	mov	qword ptr [rsp + 0x30], r11
     958:      	mov	qword ptr [rsp + 0x70], r8
     95d:      	vinsertps	xmm12, xmm5, dword ptr [rcx + r8 + 0x80], 0x20 # xmm12 = xmm5[0,1],mem[0],xmm5[3]
     968:      	vinsertf128	ymm5, ymm0, xmm6, 0x1
     96e:      	vinsertf128	ymm6, ymm1, xmm7, 0x1
     974:      	vinsertps	xmm1, xmm12, dword ptr [rcx + r10 + 0x80], 0x30 # xmm1 = xmm12[0,1,2],mem[0]
     97f:      	vinsertf128	ymm2, ymm2, xmm3, 0x1
     985:      	vinsertf128	ymm0, ymm4, xmm11, 0x1
     98b:      	mov	qword ptr [rsp + 0x68], rbx
     990:      	vinsertps	xmm3, xmm9, dword ptr [rcx + rbx + 0x80], 0x10 # xmm3 = xmm9[0],mem[0],xmm9[2,3]
     99b:      	vmulps	ymm7, ymm2, ymm0
     99f:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
     9a5:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x80], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     9b0:      	vmulps	ymm8, ymm6, ymm4
     9b4:      	mov	qword ptr [rsp + 0x28], r12
     9b9:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0x80], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     9c4:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
     9ca:      	vmulps	ymm3, ymm5, ymm4
     9ce:      	vmovss	xmm9, dword ptr [rcx + rbp + 0x8c]
     9d7:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r15 + 0x8c], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
     9e2:      	vmulps	ymm10, ymm2, ymm1
     9e6:      	vmulps	ymm11, ymm6, ymm1
     9ea:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r8 + 0x8c], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
     9f5:      	vsubps	ymm7, ymm7, ymm8
     9fa:      	vmulps	ymm8, ymm5, ymm0
     9fe:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r10 + 0x8c], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     a09:      	vsubps	ymm10, ymm3, ymm10
     a0e:      	vmovss	xmm3, dword ptr [rcx + r11 + 0x8c]
     a18:      	vinsertps	xmm12, xmm3, dword ptr [rcx + rbx + 0x8c], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
     a23:      	vsubps	ymm8, ymm11, ymm8
     a28:      	vaddps	ymm3, ymm7, ymm7
     a2c:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r13 + 0x8c], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
     a37:      	vaddps	ymm7, ymm10, ymm10
     a3c:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r12 + 0x8c], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
     a47:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
     a4d:      	vaddps	ymm8, ymm8, ymm8
     a52:      	vmulps	ymm10, ymm9, ymm3
     a56:      	vmulps	ymm11, ymm9, ymm7
     a5a:      	vmulps	ymm9, ymm9, ymm8
     a5f:      	vaddps	ymm5, ymm10, ymm5
     a63:      	vaddps	ymm6, ymm11, ymm6
     a67:      	vmulps	ymm10, ymm8, ymm0
     a6b:      	vmulps	ymm11, ymm4, ymm7
     a6f:      	vaddps	ymm2, ymm9, ymm2
     a73:      	vsubps	ymm9, ymm10, ymm11
     a78:      	vmulps	ymm4, ymm4, ymm3
     a7c:      	vmulps	ymm8, ymm8, ymm1
     a80:      	vaddps	ymm5, ymm9, ymm5
     a84:      	vmovss	dword ptr [rdx + rax], xmm5
     a89:      	mov	r10, qword ptr [rsp + 0x50]
     a8e:      	vextractps	dword ptr [rdx + r10], xmm5, 0x1
     a95:      	vsubps	ymm4, ymm4, ymm8
     a9a:      	vextractps	dword ptr [rdx + r14], xmm5, 0x2
     aa1:      	mov	rbx, qword ptr [rsp + 0x98]
     aa9:      	vextractps	dword ptr [rdx + rbx], xmm5, 0x3
     ab0:      	vextractf128	xmm5, ymm5, 0x1
     ab6:      	mov	r8, qword ptr [rsp + 0x20]
     abb:      	vmovss	dword ptr [rdx + r8], xmm5
     ac1:      	mov	r11, qword ptr [rsp + 0x58]
     ac6:      	vextractps	dword ptr [rdx + r11], xmm5, 0x1
     acd:      	vaddps	ymm4, ymm6, ymm4
     ad1:      	mov	r12, rdi
     ad4:      	vextractps	dword ptr [rdx + rdi], xmm5, 0x2
     adb:      	vmulps	ymm1, ymm1, ymm7
     adf:      	vextractps	dword ptr [rdx + r9], xmm5, 0x3
     ae6:      	vmovss	dword ptr [rdx + rax + 0x4], xmm4
     aec:      	mov	rdi, rax
     aef:      	mov	qword ptr [rsp + 0x38], rax
     af4:      	vextractps	dword ptr [rdx + r10 + 0x4], xmm4, 0x1
     afc:      	vmulps	ymm0, ymm0, ymm3
     b00:      	vextractps	dword ptr [rdx + r14 + 0x4], xmm4, 0x2
     b08:      	vextractf128	xmm3, ymm4, 0x1
     b0e:      	vextractps	dword ptr [rdx + rbx + 0x4], xmm4, 0x3
     b16:      	mov	rax, r8
     b19:      	vmovss	dword ptr [rdx + r8 + 0x4], xmm3
     b20:      	vextractps	dword ptr [rdx + r11 + 0x4], xmm3, 0x1
     b28:      	vsubps	ymm0, ymm1, ymm0
     b2c:      	mov	qword ptr [rsp + 0x8], r12
     b31:      	vextractps	dword ptr [rdx + r12 + 0x4], xmm3, 0x2
     b39:      	vaddps	ymm0, ymm2, ymm0
     b3d:      	vextractps	dword ptr [rdx + r9 + 0x4], xmm3, 0x3
     b45:      	mov	qword ptr [rsp + 0x10], r9
     b4a:      	vmovss	dword ptr [rdx + rdi + 0x8], xmm0
     b50:      	vextractps	dword ptr [rdx + r10 + 0x8], xmm0, 0x1
     b58:      	vextractps	dword ptr [rdx + r14 + 0x8], xmm0, 0x2
     b60:      	vextractf128	xmm1, ymm0, 0x1
     b66:      	vextractps	dword ptr [rdx + rbx + 0x8], xmm0, 0x3
     b6e:      	mov	r8, rbx
     b71:      	vmovss	dword ptr [rdx + rax + 0x8], xmm1
     b77:      	vextractps	dword ptr [rdx + r11 + 0x8], xmm1, 0x1
     b7f:      	vextractps	dword ptr [rdx + r12 + 0x8], xmm1, 0x2
     b87:      	vextractps	dword ptr [rdx + r9 + 0x8], xmm1, 0x3
     b8f:      	vmovss	xmm0, dword ptr [rcx + rbp + 0x10]
     b95:      	vmovss	xmm1, dword ptr [rcx + rbp + 0x14]
     b9b:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r15 + 0x10], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     ba3:      	vmovss	xmm2, dword ptr [rcx + rbp + 0x18]
     ba9:      	mov	r10, qword ptr [rsp + 0x30]
     bae:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x10]
     bb5:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x14]
     bbc:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x18]
     bc3:      	mov	rdi, qword ptr [rsp + 0x68]
     bc8:      	vinsertps	xmm3, xmm3, dword ptr [rcx + rdi + 0x10], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     bd0:      	mov	r11, qword ptr [rsp + 0x70]
     bd5:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r11 + 0x10], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     bdd:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r15 + 0x14], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     be5:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x10], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     bed:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rdi + 0x14], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     bf5:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0x14], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     bfd:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r15 + 0x18], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     c05:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x14], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     c0d:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rdi + 0x18], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     c15:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r11 + 0x18], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     c1d:      	vmovss	xmm6, dword ptr [rcx + rbp + 0x94]
     c26:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x18], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
     c2e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r15 + 0x94], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
     c39:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0x94], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     c44:      	vmovss	xmm7, dword ptr [rcx + r10 + 0x94]
     c4e:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x10], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
     c56:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rdi + 0x94], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
     c61:      	mov	r9, qword ptr [rsp + 0x28]
     c66:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x10], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     c6e:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r13 + 0x94], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
     c79:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x14], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
     c81:      	vmovss	xmm8, dword ptr [rcx + rbp + 0x98]
     c8a:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x14], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
     c92:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r15 + 0x98], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
     c9d:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x18], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
     ca5:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r11 + 0x98], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
     cb0:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x18], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
     cb8:      	vmovss	xmm5, dword ptr [rcx + rbp + 0x90]
     cc1:      	vmovss	xmm10, dword ptr [rcx + r10 + 0x98]
     ccb:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0x94], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
     cd6:      	vinsertps	xmm6, xmm10, dword ptr [rcx + rdi + 0x98], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
     ce1:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0x94], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
     cec:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0x98], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
     cf7:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0x98], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
     d02:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x90], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     d0d:      	mov	qword ptr [rsp + 0x90], r15
     d15:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0x98], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
     d20:      	vmovss	xmm12, dword ptr [rcx + r10 + 0x90]
     d2a:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r11 + 0x90], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
     d35:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
     d3b:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
     d41:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0x90], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
     d4c:      	mov	qword ptr [rsp + 0x40], rsi
     d51:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
     d57:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
     d5d:      	vinsertps	xmm3, xmm12, dword ptr [rcx + rdi + 0x90], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
     d68:      	vmulps	ymm7, ymm2, ymm0
     d6c:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
     d72:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x90], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     d7d:      	vmulps	ymm8, ymm6, ymm4
     d81:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x90], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
     d8c:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
     d92:      	vmulps	ymm3, ymm5, ymm4
     d96:      	vmovss	xmm9, dword ptr [rcx + rbp + 0x9c]
     d9f:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r15 + 0x9c], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
     daa:      	vmulps	ymm10, ymm2, ymm1
     dae:      	vmulps	ymm11, ymm6, ymm1
     db2:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0x9c], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
     dbd:      	vsubps	ymm7, ymm7, ymm8
     dc2:      	vmulps	ymm8, ymm5, ymm0
     dc6:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0x9c], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
     dd1:      	vsubps	ymm10, ymm3, ymm10
     dd6:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x9c]
     de0:      	vinsertps	xmm12, xmm3, dword ptr [rcx + rdi + 0x9c], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
     deb:      	vsubps	ymm8, ymm11, ymm8
     df0:      	vaddps	ymm3, ymm7, ymm7
     df4:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r13 + 0x9c], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
     dff:      	vaddps	ymm7, ymm10, ymm10
     e04:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0x9c], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
     e0f:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
     e15:      	vaddps	ymm8, ymm8, ymm8
     e1a:      	vmulps	ymm10, ymm9, ymm3
     e1e:      	vmulps	ymm11, ymm9, ymm7
     e22:      	vmulps	ymm9, ymm9, ymm8
     e27:      	vaddps	ymm5, ymm10, ymm5
     e2b:      	vaddps	ymm6, ymm11, ymm6
     e2f:      	vmulps	ymm10, ymm8, ymm0
     e33:      	vmulps	ymm11, ymm4, ymm7
     e37:      	vaddps	ymm2, ymm9, ymm2
     e3b:      	vsubps	ymm9, ymm10, ymm11
     e40:      	vmulps	ymm4, ymm4, ymm3
     e44:      	vmulps	ymm8, ymm8, ymm1
     e48:      	vaddps	ymm5, ymm9, ymm5
     e4c:      	mov	r9, qword ptr [rsp + 0x38]
     e51:      	vmovss	dword ptr [rdx + r9 + 0xc], xmm5
     e58:      	mov	r12, qword ptr [rsp + 0x50]
     e5d:      	vextractps	dword ptr [rdx + r12 + 0xc], xmm5, 0x1
     e65:      	vsubps	ymm4, ymm4, ymm8
     e6a:      	mov	rdi, r14
     e6d:      	vextractps	dword ptr [rdx + r14 + 0xc], xmm5, 0x2
     e75:      	vextractps	dword ptr [rdx + rbx + 0xc], xmm5, 0x3
     e7d:      	vextractf128	xmm5, ymm5, 0x1
     e83:      	mov	rax, qword ptr [rsp + 0x20]
     e88:      	vmovss	dword ptr [rdx + rax + 0xc], xmm5
     e8e:      	mov	r14, qword ptr [rsp + 0x58]
     e93:      	vextractps	dword ptr [rdx + r14 + 0xc], xmm5, 0x1
     e9b:      	vaddps	ymm4, ymm6, ymm4
     e9f:      	mov	r15, qword ptr [rsp + 0x8]
     ea4:      	vextractps	dword ptr [rdx + r15 + 0xc], xmm5, 0x2
     eac:      	vmulps	ymm1, ymm1, ymm7
     eb0:      	mov	rbx, qword ptr [rsp + 0x10]
     eb5:      	vextractps	dword ptr [rdx + rbx + 0xc], xmm5, 0x3
     ebd:      	vmovss	dword ptr [rdx + r9 + 0x10], xmm4
     ec4:      	vextractps	dword ptr [rdx + r12 + 0x10], xmm4, 0x1
     ecc:      	vmulps	ymm0, ymm0, ymm3
     ed0:      	vextractps	dword ptr [rdx + rdi + 0x10], xmm4, 0x2
     ed8:      	vextractf128	xmm3, ymm4, 0x1
     ede:      	vextractps	dword ptr [rdx + r8 + 0x10], xmm4, 0x3
     ee6:      	vmovss	dword ptr [rdx + rax + 0x10], xmm3
     eec:      	vextractps	dword ptr [rdx + r14 + 0x10], xmm3, 0x1
     ef4:      	vsubps	ymm0, ymm1, ymm0
     ef8:      	vextractps	dword ptr [rdx + r15 + 0x10], xmm3, 0x2
     f00:      	vaddps	ymm0, ymm2, ymm0
     f04:      	mov	r11, rbx
     f07:      	vextractps	dword ptr [rdx + rbx + 0x10], xmm3, 0x3
     f0f:      	vmovss	dword ptr [rdx + r9 + 0x14], xmm0
     f16:      	mov	rbx, r9
     f19:      	vextractps	dword ptr [rdx + r12 + 0x14], xmm0, 0x1
     f21:      	vextractps	dword ptr [rdx + rdi + 0x14], xmm0, 0x2
     f29:      	vextractf128	xmm1, ymm0, 0x1
     f2f:      	vextractps	dword ptr [rdx + r8 + 0x14], xmm0, 0x3
     f37:      	vmovss	dword ptr [rdx + rax + 0x14], xmm1
     f3d:      	vextractps	dword ptr [rdx + r14 + 0x14], xmm1, 0x1
     f45:      	vextractps	dword ptr [rdx + r15 + 0x14], xmm1, 0x2
     f4d:      	vextractps	dword ptr [rdx + r11 + 0x14], xmm1, 0x3
     f55:      	mov	r15, rbp
     f58:      	vmovss	xmm0, dword ptr [rcx + rbp + 0x20]
     f5e:      	vmovss	xmm1, dword ptr [rcx + rbp + 0x24]
     f64:      	mov	rbp, qword ptr [rsp + 0x90]
     f6c:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x20], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
     f74:      	vmovss	xmm2, dword ptr [rcx + r15 + 0x28]
     f7b:      	mov	rax, r15
     f7e:      	mov	r10, qword ptr [rsp + 0x30]
     f83:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x20]
     f8a:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x24]
     f91:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x28]
     f98:      	mov	r15, qword ptr [rsp + 0x68]
     f9d:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x20], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
     fa5:      	mov	r11, qword ptr [rsp + 0x70]
     faa:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r11 + 0x20], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
     fb2:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x24], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
     fba:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x20], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
     fc2:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x24], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
     fca:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r11 + 0x24], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
     fd2:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x28], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
     fda:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x24], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
     fe2:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x28], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
     fea:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r11 + 0x28], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
     ff2:      	vmovss	xmm6, dword ptr [rcx + rax + 0xa4]
     ffb:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x28], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1003:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xa4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    100e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0xa4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1019:      	vmovss	xmm7, dword ptr [rcx + r10 + 0xa4]
    1023:      	mov	rsi, qword ptr [rsp + 0x40]
    1028:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x20], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    1030:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xa4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    103b:      	mov	r9, qword ptr [rsp + 0x28]
    1040:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x20], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1048:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r13 + 0xa4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1053:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x24], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    105b:      	vmovss	xmm8, dword ptr [rcx + rax + 0xa8]
    1064:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x24], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    106c:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xa8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1077:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x28], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    107f:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r11 + 0xa8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    108a:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x28], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    1092:      	vmovss	xmm5, dword ptr [rcx + rax + 0xa0]
    109b:      	mov	qword ptr [rsp + 0x60], rax
    10a0:      	vmovss	xmm10, dword ptr [rcx + r10 + 0xa8]
    10aa:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xa4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    10b5:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xa8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    10c0:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0xa4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    10cb:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xa8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    10d6:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xa8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    10e1:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xa0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    10ec:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0xa8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    10f7:      	vmovss	xmm12, dword ptr [rcx + r10 + 0xa0]
    1101:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r11 + 0xa0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    110c:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    1112:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    1118:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xa0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    1123:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    1129:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    112f:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xa0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    113a:      	vmulps	ymm7, ymm2, ymm0
    113e:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    1144:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0xa0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    114f:      	vmulps	ymm8, ymm6, ymm4
    1153:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0xa0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    115e:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    1164:      	vmulps	ymm3, ymm5, ymm4
    1168:      	vmovss	xmm9, dword ptr [rcx + rax + 0xac]
    1171:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xac], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    117c:      	vmulps	ymm10, ymm2, ymm1
    1180:      	vmulps	ymm11, ymm6, ymm1
    1184:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r11 + 0xac], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    118f:      	vsubps	ymm7, ymm7, ymm8
    1194:      	vmulps	ymm8, ymm5, ymm0
    1198:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xac], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    11a3:      	vsubps	ymm10, ymm3, ymm10
    11a8:      	vmovss	xmm3, dword ptr [rcx + r10 + 0xac]
    11b2:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xac], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    11bd:      	vsubps	ymm8, ymm11, ymm8
    11c2:      	vaddps	ymm3, ymm7, ymm7
    11c6:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r13 + 0xac], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    11d1:      	vaddps	ymm7, ymm10, ymm10
    11d6:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0xac], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    11e1:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    11e7:      	vaddps	ymm8, ymm8, ymm8
    11ec:      	vmulps	ymm10, ymm9, ymm3
    11f0:      	vmulps	ymm11, ymm9, ymm7
    11f4:      	vmulps	ymm9, ymm9, ymm8
    11f9:      	vaddps	ymm5, ymm10, ymm5
    11fd:      	vaddps	ymm6, ymm11, ymm6
    1201:      	vmulps	ymm10, ymm8, ymm0
    1205:      	vmulps	ymm11, ymm4, ymm7
    1209:      	vaddps	ymm2, ymm9, ymm2
    120d:      	vsubps	ymm9, ymm10, ymm11
    1212:      	vmulps	ymm4, ymm4, ymm3
    1216:      	vmulps	ymm8, ymm8, ymm1
    121a:      	vaddps	ymm5, ymm9, ymm5
    121e:      	vmovss	dword ptr [rdx + rbx + 0x18], xmm5
    1224:      	vextractps	dword ptr [rdx + r12 + 0x18], xmm5, 0x1
    122c:      	vsubps	ymm4, ymm4, ymm8
    1231:      	mov	r9, rdi
    1234:      	vextractps	dword ptr [rdx + rdi + 0x18], xmm5, 0x2
    123c:      	vextractps	dword ptr [rdx + r8 + 0x18], xmm5, 0x3
    1244:      	vextractf128	xmm5, ymm5, 0x1
    124a:      	mov	r11, qword ptr [rsp + 0x20]
    124f:      	vmovss	dword ptr [rdx + r11 + 0x18], xmm5
    1256:      	mov	rsi, r14
    1259:      	vextractps	dword ptr [rdx + r14 + 0x18], xmm5, 0x1
    1261:      	vaddps	ymm4, ymm6, ymm4
    1265:      	mov	r14, qword ptr [rsp + 0x8]
    126a:      	vextractps	dword ptr [rdx + r14 + 0x18], xmm5, 0x2
    1272:      	vmulps	ymm1, ymm1, ymm7
    1276:      	mov	r15, qword ptr [rsp + 0x10]
    127b:      	vextractps	dword ptr [rdx + r15 + 0x18], xmm5, 0x3
    1283:      	vmovss	dword ptr [rdx + rbx + 0x1c], xmm4
    1289:      	vextractps	dword ptr [rdx + r12 + 0x1c], xmm4, 0x1
    1291:      	mov	rdi, r12
    1294:      	vmulps	ymm0, ymm0, ymm3
    1298:      	vextractps	dword ptr [rdx + r9 + 0x1c], xmm4, 0x2
    12a0:      	mov	qword ptr [rsp + 0x80], r9
    12a8:      	vextractf128	xmm3, ymm4, 0x1
    12ae:      	vextractps	dword ptr [rdx + r8 + 0x1c], xmm4, 0x3
    12b6:      	vmovss	dword ptr [rdx + r11 + 0x1c], xmm3
    12bd:      	vextractps	dword ptr [rdx + rsi + 0x1c], xmm3, 0x1
    12c5:      	vsubps	ymm0, ymm1, ymm0
    12c9:      	vextractps	dword ptr [rdx + r14 + 0x1c], xmm3, 0x2
    12d1:      	vaddps	ymm0, ymm2, ymm0
    12d5:      	vextractps	dword ptr [rdx + r15 + 0x1c], xmm3, 0x3
    12dd:      	vmovss	dword ptr [rdx + rbx + 0x20], xmm0
    12e3:      	vextractps	dword ptr [rdx + rdi + 0x20], xmm0, 0x1
    12eb:      	vextractps	dword ptr [rdx + r9 + 0x20], xmm0, 0x2
    12f3:      	vextractf128	xmm1, ymm0, 0x1
    12f9:      	vextractps	dword ptr [rdx + r8 + 0x20], xmm0, 0x3
    1301:      	vmovss	dword ptr [rdx + r11 + 0x20], xmm1
    1308:      	vextractps	dword ptr [rdx + rsi + 0x20], xmm1, 0x1
    1310:      	mov	rbx, rsi
    1313:      	vextractps	dword ptr [rdx + r14 + 0x20], xmm1, 0x2
    131b:      	vextractps	dword ptr [rdx + r15 + 0x20], xmm1, 0x3
    1323:      	mov	r14, qword ptr [rsp + 0x60]
    1328:      	vmovss	xmm0, dword ptr [rcx + r14 + 0x30]
    132f:      	vmovss	xmm1, dword ptr [rcx + r14 + 0x34]
    1336:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x30], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    133e:      	vmovss	xmm2, dword ptr [rcx + r14 + 0x38]
    1345:      	mov	r10, qword ptr [rsp + 0x30]
    134a:      	vmovss	xmm3, dword ptr [rcx + r10 + 0x30]
    1351:      	vmovss	xmm4, dword ptr [rcx + r10 + 0x34]
    1358:      	vmovss	xmm5, dword ptr [rcx + r10 + 0x38]
    135f:      	mov	r15, qword ptr [rsp + 0x68]
    1364:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x30], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    136c:      	mov	rax, qword ptr [rsp + 0x70]
    1371:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rax + 0x30], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    1379:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x34], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1381:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0x30], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1389:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x34], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    1391:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rax + 0x34], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1399:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x38], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    13a1:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0x34], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    13a9:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x38], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    13b1:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rax + 0x38], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    13b9:      	vmovss	xmm6, dword ptr [rcx + r14 + 0xb4]
    13c3:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0x38], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    13cb:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xb4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    13d6:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rax + 0xb4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    13e1:      	vmovss	xmm7, dword ptr [rcx + r10 + 0xb4]
    13eb:      	mov	rsi, qword ptr [rsp + 0x40]
    13f0:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x30], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    13f8:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xb4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1403:      	mov	r9, qword ptr [rsp + 0x28]
    1408:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x30], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1410:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r13 + 0xb4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    141b:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x34], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1423:      	vmovss	xmm8, dword ptr [rcx + r14 + 0xb8]
    142d:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x34], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    1435:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xb8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1440:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x38], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1448:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rax + 0xb8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1453:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x38], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    145b:      	vmovss	xmm5, dword ptr [rcx + r14 + 0xb0]
    1465:      	vmovss	xmm10, dword ptr [rcx + r10 + 0xb8]
    146f:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xb4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    147a:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xb8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    1485:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0xb4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1490:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xb8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    149b:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xb8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    14a6:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xb0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    14b1:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0xb8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    14bc:      	vmovss	xmm12, dword ptr [rcx + r10 + 0xb0]
    14c6:      	vinsertps	xmm13, xmm5, dword ptr [rcx + rax + 0xb0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    14d1:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    14d7:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    14dd:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xb0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    14e8:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    14ee:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    14f4:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xb0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    14ff:      	vmulps	ymm7, ymm2, ymm0
    1503:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    1509:      	mov	qword ptr [rsp + 0x78], r13
    150e:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0xb0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1519:      	vmulps	ymm8, ymm6, ymm4
    151d:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0xb0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1528:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    152e:      	vmulps	ymm3, ymm5, ymm4
    1532:      	vmovss	xmm9, dword ptr [rcx + r14 + 0xbc]
    153c:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xbc], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1547:      	vmulps	ymm10, ymm2, ymm1
    154b:      	vmulps	ymm11, ymm6, ymm1
    154f:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rax + 0xbc], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    155a:      	vsubps	ymm7, ymm7, ymm8
    155f:      	vmulps	ymm8, ymm5, ymm0
    1563:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xbc], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    156e:      	vsubps	ymm10, ymm3, ymm10
    1573:      	vmovss	xmm3, dword ptr [rcx + r10 + 0xbc]
    157d:      	mov	rsi, r10
    1580:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xbc], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    158b:      	vsubps	ymm8, ymm11, ymm8
    1590:      	vaddps	ymm3, ymm7, ymm7
    1594:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r13 + 0xbc], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    159f:      	vaddps	ymm7, ymm10, ymm10
    15a4:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0xbc], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    15af:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    15b5:      	vaddps	ymm8, ymm8, ymm8
    15ba:      	vmulps	ymm10, ymm9, ymm3
    15be:      	vmulps	ymm11, ymm9, ymm7
    15c2:      	vmulps	ymm9, ymm9, ymm8
    15c7:      	vaddps	ymm5, ymm10, ymm5
    15cb:      	vaddps	ymm6, ymm11, ymm6
    15cf:      	vmulps	ymm10, ymm8, ymm0
    15d3:      	vmulps	ymm11, ymm4, ymm7
    15d7:      	vaddps	ymm2, ymm9, ymm2
    15db:      	vsubps	ymm9, ymm10, ymm11
    15e0:      	vmulps	ymm4, ymm4, ymm3
    15e4:      	vmulps	ymm8, ymm8, ymm1
    15e8:      	vaddps	ymm5, ymm9, ymm5
    15ec:      	mov	r11, qword ptr [rsp + 0x38]
    15f1:      	vmovss	dword ptr [rdx + r11 + 0x24], xmm5
    15f8:      	mov	r10, rdi
    15fb:      	vextractps	dword ptr [rdx + rdi + 0x24], xmm5, 0x1
    1603:      	vsubps	ymm4, ymm4, ymm8
    1608:      	mov	r12, qword ptr [rsp + 0x80]
    1610:      	vextractps	dword ptr [rdx + r12 + 0x24], xmm5, 0x2
    1618:      	mov	rdi, r8
    161b:      	vextractps	dword ptr [rdx + r8 + 0x24], xmm5, 0x3
    1623:      	vextractf128	xmm5, ymm5, 0x1
    1629:      	mov	r9, qword ptr [rsp + 0x20]
    162e:      	vmovss	dword ptr [rdx + r9 + 0x24], xmm5
    1635:      	vextractps	dword ptr [rdx + rbx + 0x24], xmm5, 0x1
    163d:      	vaddps	ymm4, ymm6, ymm4
    1641:      	mov	r8, qword ptr [rsp + 0x8]
    1646:      	vextractps	dword ptr [rdx + r8 + 0x24], xmm5, 0x2
    164e:      	vmulps	ymm1, ymm1, ymm7
    1652:      	mov	r13, qword ptr [rsp + 0x10]
    1657:      	vextractps	dword ptr [rdx + r13 + 0x24], xmm5, 0x3
    165f:      	vmovss	dword ptr [rdx + r11 + 0x28], xmm4
    1666:      	vextractps	dword ptr [rdx + r10 + 0x28], xmm4, 0x1
    166e:      	vmulps	ymm0, ymm0, ymm3
    1672:      	vextractps	dword ptr [rdx + r12 + 0x28], xmm4, 0x2
    167a:      	vextractf128	xmm3, ymm4, 0x1
    1680:      	mov	rax, rdi
    1683:      	vextractps	dword ptr [rdx + rdi + 0x28], xmm4, 0x3
    168b:      	vmovss	dword ptr [rdx + r9 + 0x28], xmm3
    1692:      	vextractps	dword ptr [rdx + rbx + 0x28], xmm3, 0x1
    169a:      	vsubps	ymm0, ymm1, ymm0
    169e:      	vextractps	dword ptr [rdx + r8 + 0x28], xmm3, 0x2
    16a6:      	vaddps	ymm0, ymm2, ymm0
    16aa:      	vextractps	dword ptr [rdx + r13 + 0x28], xmm3, 0x3
    16b2:      	vmovss	dword ptr [rdx + r11 + 0x2c], xmm0
    16b9:      	vextractps	dword ptr [rdx + r10 + 0x2c], xmm0, 0x1
    16c1:      	vextractps	dword ptr [rdx + r12 + 0x2c], xmm0, 0x2
    16c9:      	vextractf128	xmm1, ymm0, 0x1
    16cf:      	vextractps	dword ptr [rdx + rax + 0x2c], xmm0, 0x3
    16d7:      	vmovss	dword ptr [rdx + r9 + 0x2c], xmm1
    16de:      	vextractps	dword ptr [rdx + rbx + 0x2c], xmm1, 0x1
    16e6:      	vextractps	dword ptr [rdx + r8 + 0x2c], xmm1, 0x2
    16ee:      	vextractps	dword ptr [rdx + r13 + 0x2c], xmm1, 0x3
    16f6:      	vmovss	xmm0, dword ptr [rcx + r14 + 0x40]
    16fd:      	vmovss	xmm1, dword ptr [rcx + r14 + 0x44]
    1704:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x40], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    170c:      	vmovss	xmm2, dword ptr [rcx + r14 + 0x48]
    1713:      	mov	rdi, r14
    1716:      	vmovss	xmm3, dword ptr [rcx + rsi + 0x40]
    171c:      	vmovss	xmm4, dword ptr [rcx + rsi + 0x44]
    1722:      	vmovss	xmm5, dword ptr [rcx + rsi + 0x48]
    1728:      	mov	r14, rsi
    172b:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x40], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    1733:      	mov	r13, qword ptr [rsp + 0x70]
    1738:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r13 + 0x40], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    1740:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x44], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1748:      	mov	r11, qword ptr [rsp + 0x78]
    174d:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0x40], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1755:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x44], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    175d:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0x44], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1765:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x48], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    176d:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r11 + 0x44], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1775:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x48], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    177d:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x48], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    1785:      	vmovss	xmm6, dword ptr [rcx + rdi + 0xc4]
    178e:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x48], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1796:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xc4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    17a1:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xc4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    17ac:      	vmovss	xmm7, dword ptr [rcx + rsi + 0xc4]
    17b5:      	mov	rsi, qword ptr [rsp + 0x40]
    17ba:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x40], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    17c2:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xc4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    17cd:      	mov	r12, qword ptr [rsp + 0x28]
    17d2:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0x40], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    17da:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0xc4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    17e5:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x44], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    17ed:      	vmovss	xmm8, dword ptr [rcx + rdi + 0xc8]
    17f6:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r12 + 0x44], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    17fe:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xc8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1809:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x48], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1811:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0xc8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    181c:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r12 + 0x48], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    1824:      	vmovss	xmm5, dword ptr [rcx + rdi + 0xc0]
    182d:      	vmovss	xmm10, dword ptr [rcx + r14 + 0xc8]
    1837:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xc4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    1842:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xc8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    184d:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r12 + 0xc4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1858:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0xc8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1863:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xc8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    186e:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xc0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1879:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r12 + 0xc8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    1884:      	vmovss	xmm12, dword ptr [rcx + r14 + 0xc0]
    188e:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r13 + 0xc0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    1899:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    189f:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    18a5:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xc0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    18b0:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    18b6:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    18bc:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xc0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    18c7:      	vmulps	ymm7, ymm2, ymm0
    18cb:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    18d1:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0xc0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    18dc:      	vmulps	ymm8, ymm6, ymm4
    18e0:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r12 + 0xc0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    18eb:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    18f1:      	vmulps	ymm3, ymm5, ymm4
    18f5:      	vmovss	xmm9, dword ptr [rcx + rdi + 0xcc]
    18fe:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xcc], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1909:      	vmulps	ymm10, ymm2, ymm1
    190d:      	vmulps	ymm11, ymm6, ymm1
    1911:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r13 + 0xcc], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    191c:      	vsubps	ymm7, ymm7, ymm8
    1921:      	vmulps	ymm8, ymm5, ymm0
    1925:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xcc], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    1930:      	vsubps	ymm10, ymm3, ymm10
    1935:      	vmovss	xmm3, dword ptr [rcx + r14 + 0xcc]
    193f:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xcc], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    194a:      	vsubps	ymm8, ymm11, ymm8
    194f:      	vaddps	ymm3, ymm7, ymm7
    1953:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r11 + 0xcc], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    195e:      	vaddps	ymm7, ymm10, ymm10
    1963:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r12 + 0xcc], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    196e:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    1974:      	vaddps	ymm8, ymm8, ymm8
    1979:      	vmulps	ymm10, ymm9, ymm3
    197d:      	vmulps	ymm11, ymm9, ymm7
    1981:      	vmulps	ymm9, ymm9, ymm8
    1986:      	vaddps	ymm5, ymm10, ymm5
    198a:      	vaddps	ymm6, ymm11, ymm6
    198e:      	vmulps	ymm10, ymm8, ymm0
    1992:      	vmulps	ymm11, ymm4, ymm7
    1996:      	vaddps	ymm2, ymm9, ymm2
    199a:      	vsubps	ymm9, ymm10, ymm11
    199f:      	vmulps	ymm4, ymm4, ymm3
    19a3:      	vmulps	ymm8, ymm8, ymm1
    19a7:      	vaddps	ymm5, ymm9, ymm5
    19ab:      	mov	rdi, qword ptr [rsp + 0x38]
    19b0:      	vmovss	dword ptr [rdx + rdi + 0x30], xmm5
    19b6:      	mov	rsi, qword ptr [rsp + 0x50]
    19bb:      	vextractps	dword ptr [rdx + rsi + 0x30], xmm5, 0x1
    19c3:      	vsubps	ymm4, ymm4, ymm8
    19c8:      	mov	r12, qword ptr [rsp + 0x80]
    19d0:      	vextractps	dword ptr [rdx + r12 + 0x30], xmm5, 0x2
    19d8:      	vextractps	dword ptr [rdx + rax + 0x30], xmm5, 0x3
    19e0:      	vextractf128	xmm5, ymm5, 0x1
    19e6:      	mov	r8, qword ptr [rsp + 0x20]
    19eb:      	vmovss	dword ptr [rdx + r8 + 0x30], xmm5
    19f2:      	mov	r10, rbx
    19f5:      	vextractps	dword ptr [rdx + rbx + 0x30], xmm5, 0x1
    19fd:      	vaddps	ymm4, ymm6, ymm4
    1a01:      	mov	r15, qword ptr [rsp + 0x8]
    1a06:      	vextractps	dword ptr [rdx + r15 + 0x30], xmm5, 0x2
    1a0e:      	vmulps	ymm1, ymm1, ymm7
    1a12:      	mov	rbx, qword ptr [rsp + 0x10]
    1a17:      	vextractps	dword ptr [rdx + rbx + 0x30], xmm5, 0x3
    1a1f:      	vmovss	dword ptr [rdx + rdi + 0x34], xmm4
    1a25:      	vextractps	dword ptr [rdx + rsi + 0x34], xmm4, 0x1
    1a2d:      	vmulps	ymm0, ymm0, ymm3
    1a31:      	vextractps	dword ptr [rdx + r12 + 0x34], xmm4, 0x2
    1a39:      	vextractf128	xmm3, ymm4, 0x1
    1a3f:      	vextractps	dword ptr [rdx + rax + 0x34], xmm4, 0x3
    1a47:      	vmovss	dword ptr [rdx + r8 + 0x34], xmm3
    1a4e:      	vextractps	dword ptr [rdx + r10 + 0x34], xmm3, 0x1
    1a56:      	vsubps	ymm0, ymm1, ymm0
    1a5a:      	vextractps	dword ptr [rdx + r15 + 0x34], xmm3, 0x2
    1a62:      	vaddps	ymm0, ymm2, ymm0
    1a66:      	vextractps	dword ptr [rdx + rbx + 0x34], xmm3, 0x3
    1a6e:      	vmovss	dword ptr [rdx + rdi + 0x38], xmm0
    1a74:      	vextractps	dword ptr [rdx + rsi + 0x38], xmm0, 0x1
    1a7c:      	vextractps	dword ptr [rdx + r12 + 0x38], xmm0, 0x2
    1a84:      	vextractf128	xmm1, ymm0, 0x1
    1a8a:      	vextractps	dword ptr [rdx + rax + 0x38], xmm0, 0x3
    1a92:      	vmovss	dword ptr [rdx + r8 + 0x38], xmm1
    1a99:      	vextractps	dword ptr [rdx + r10 + 0x38], xmm1, 0x1
    1aa1:      	vextractps	dword ptr [rdx + r15 + 0x38], xmm1, 0x2
    1aa9:      	vextractps	dword ptr [rdx + rbx + 0x38], xmm1, 0x3
    1ab1:      	mov	rdi, qword ptr [rsp + 0x60]
    1ab6:      	vmovss	xmm0, dword ptr [rcx + rdi + 0x50]
    1abc:      	vmovss	xmm1, dword ptr [rcx + rdi + 0x54]
    1ac2:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x50], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    1aca:      	vmovss	xmm2, dword ptr [rcx + rdi + 0x58]
    1ad0:      	mov	r14, qword ptr [rsp + 0x30]
    1ad5:      	vmovss	xmm3, dword ptr [rcx + r14 + 0x50]
    1adc:      	vmovss	xmm4, dword ptr [rcx + r14 + 0x54]
    1ae3:      	vmovss	xmm5, dword ptr [rcx + r14 + 0x58]
    1aea:      	mov	r15, qword ptr [rsp + 0x68]
    1aef:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x50], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    1af7:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r13 + 0x50], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    1aff:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x54], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1b07:      	mov	r11, qword ptr [rsp + 0x78]
    1b0c:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0x50], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1b14:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x54], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    1b1c:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0x54], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1b24:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x58], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    1b2c:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r11 + 0x54], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1b34:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x58], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1b3c:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x58], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    1b44:      	vmovss	xmm6, dword ptr [rcx + rdi + 0xd4]
    1b4d:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x58], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1b55:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xd4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    1b60:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xd4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1b6b:      	vmovss	xmm7, dword ptr [rcx + r14 + 0xd4]
    1b75:      	mov	rsi, qword ptr [rsp + 0x40]
    1b7a:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x50], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    1b82:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xd4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1b8d:      	mov	r9, qword ptr [rsp + 0x28]
    1b92:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x50], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1b9a:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0xd4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1ba5:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x54], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1bad:      	vmovss	xmm8, dword ptr [rcx + rdi + 0xd8]
    1bb6:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x54], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    1bbe:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xd8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1bc9:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x58], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1bd1:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0xd8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1bdc:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x58], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    1be4:      	vmovss	xmm5, dword ptr [rcx + rdi + 0xd0]
    1bed:      	vmovss	xmm10, dword ptr [rcx + r14 + 0xd8]
    1bf7:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xd4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    1c02:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xd8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    1c0d:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0xd4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1c18:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0xd8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1c23:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xd8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    1c2e:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xd0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1c39:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0xd8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    1c44:      	vmovss	xmm12, dword ptr [rcx + r14 + 0xd0]
    1c4e:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r13 + 0xd0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    1c59:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    1c5f:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    1c65:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xd0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    1c70:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    1c76:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    1c7c:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xd0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    1c87:      	vmulps	ymm7, ymm2, ymm0
    1c8b:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    1c91:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0xd0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1c9c:      	vmulps	ymm8, ymm6, ymm4
    1ca0:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0xd0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1cab:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    1cb1:      	vmulps	ymm3, ymm5, ymm4
    1cb5:      	vmovss	xmm9, dword ptr [rcx + rdi + 0xdc]
    1cbe:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xdc], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    1cc9:      	vmulps	ymm10, ymm2, ymm1
    1ccd:      	vmulps	ymm11, ymm6, ymm1
    1cd1:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r13 + 0xdc], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    1cdc:      	vsubps	ymm7, ymm7, ymm8
    1ce1:      	vmulps	ymm8, ymm5, ymm0
    1ce5:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xdc], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    1cf0:      	vsubps	ymm10, ymm3, ymm10
    1cf5:      	vmovss	xmm3, dword ptr [rcx + r14 + 0xdc]
    1cff:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xdc], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    1d0a:      	vsubps	ymm8, ymm11, ymm8
    1d0f:      	vaddps	ymm3, ymm7, ymm7
    1d13:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r11 + 0xdc], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    1d1e:      	vaddps	ymm7, ymm10, ymm10
    1d23:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0xdc], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    1d2e:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    1d34:      	vaddps	ymm8, ymm8, ymm8
    1d39:      	vmulps	ymm10, ymm9, ymm3
    1d3d:      	vmulps	ymm11, ymm9, ymm7
    1d41:      	vmulps	ymm9, ymm9, ymm8
    1d46:      	vaddps	ymm5, ymm10, ymm5
    1d4a:      	vaddps	ymm6, ymm11, ymm6
    1d4e:      	vmulps	ymm10, ymm8, ymm0
    1d52:      	vmulps	ymm11, ymm4, ymm7
    1d56:      	vaddps	ymm2, ymm9, ymm2
    1d5a:      	vsubps	ymm9, ymm10, ymm11
    1d5f:      	vmulps	ymm4, ymm4, ymm3
    1d63:      	vmulps	ymm8, ymm8, ymm1
    1d67:      	vaddps	ymm5, ymm9, ymm5
    1d6b:      	mov	r8, qword ptr [rsp + 0x38]
    1d70:      	vmovss	dword ptr [rdx + r8 + 0x3c], xmm5
    1d77:      	mov	rdi, qword ptr [rsp + 0x50]
    1d7c:      	vextractps	dword ptr [rdx + rdi + 0x3c], xmm5, 0x1
    1d84:      	vsubps	ymm4, ymm4, ymm8
    1d89:      	vextractps	dword ptr [rdx + r12 + 0x3c], xmm5, 0x2
    1d91:      	vextractps	dword ptr [rdx + rax + 0x3c], xmm5, 0x3
    1d99:      	vextractf128	xmm5, ymm5, 0x1
    1d9f:      	mov	r14, qword ptr [rsp + 0x20]
    1da4:      	vmovss	dword ptr [rdx + r14 + 0x3c], xmm5
    1dab:      	mov	r9, qword ptr [rsp + 0x58]
    1db0:      	vextractps	dword ptr [rdx + r9 + 0x3c], xmm5, 0x1
    1db8:      	vaddps	ymm4, ymm6, ymm4
    1dbc:      	mov	rsi, qword ptr [rsp + 0x8]
    1dc1:      	vextractps	dword ptr [rdx + rsi + 0x3c], xmm5, 0x2
    1dc9:      	vmulps	ymm1, ymm1, ymm7
    1dcd:      	mov	r11, rbx
    1dd0:      	vextractps	dword ptr [rdx + rbx + 0x3c], xmm5, 0x3
    1dd8:      	vmovss	dword ptr [rdx + r8 + 0x40], xmm4
    1ddf:      	mov	rbx, r8
    1de2:      	vextractps	dword ptr [rdx + rdi + 0x40], xmm4, 0x1
    1dea:      	vmulps	ymm0, ymm0, ymm3
    1dee:      	vextractps	dword ptr [rdx + r12 + 0x40], xmm4, 0x2
    1df6:      	vextractf128	xmm3, ymm4, 0x1
    1dfc:      	mov	r8, rax
    1dff:      	vextractps	dword ptr [rdx + rax + 0x40], xmm4, 0x3
    1e07:      	vmovss	dword ptr [rdx + r14 + 0x40], xmm3
    1e0e:      	vextractps	dword ptr [rdx + r9 + 0x40], xmm3, 0x1
    1e16:      	vsubps	ymm0, ymm1, ymm0
    1e1a:      	vextractps	dword ptr [rdx + rsi + 0x40], xmm3, 0x2
    1e22:      	vaddps	ymm0, ymm2, ymm0
    1e26:      	vextractps	dword ptr [rdx + r11 + 0x40], xmm3, 0x3
    1e2e:      	vmovss	dword ptr [rdx + rbx + 0x44], xmm0
    1e34:      	vextractps	dword ptr [rdx + rdi + 0x44], xmm0, 0x1
    1e3c:      	vextractps	dword ptr [rdx + r12 + 0x44], xmm0, 0x2
    1e44:      	vextractf128	xmm1, ymm0, 0x1
    1e4a:      	vextractps	dword ptr [rdx + rax + 0x44], xmm0, 0x3
    1e52:      	vmovss	dword ptr [rdx + r14 + 0x44], xmm1
    1e59:      	mov	rbx, r14
    1e5c:      	vextractps	dword ptr [rdx + r9 + 0x44], xmm1, 0x1
    1e64:      	vextractps	dword ptr [rdx + rsi + 0x44], xmm1, 0x2
    1e6c:      	vextractps	dword ptr [rdx + r11 + 0x44], xmm1, 0x3
    1e74:      	mov	rdi, qword ptr [rsp + 0x60]
    1e79:      	vmovss	xmm0, dword ptr [rcx + rdi + 0x60]
    1e7f:      	vmovss	xmm1, dword ptr [rcx + rdi + 0x64]
    1e85:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x60], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    1e8d:      	vmovss	xmm2, dword ptr [rcx + rdi + 0x68]
    1e93:      	mov	rax, qword ptr [rsp + 0x30]
    1e98:      	vmovss	xmm3, dword ptr [rcx + rax + 0x60]
    1e9e:      	vmovss	xmm4, dword ptr [rcx + rax + 0x64]
    1ea4:      	vmovss	xmm5, dword ptr [rcx + rax + 0x68]
    1eaa:      	mov	r12, r15
    1ead:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r15 + 0x60], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    1eb5:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r13 + 0x60], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    1ebd:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x64], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    1ec5:      	mov	r11, qword ptr [rsp + 0x78]
    1eca:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0x60], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    1ed2:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r15 + 0x64], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    1eda:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0x64], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    1ee2:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x68], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    1eea:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r11 + 0x64], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    1ef2:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r15 + 0x68], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1efa:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x68], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    1f02:      	vmovss	xmm6, dword ptr [rcx + rdi + 0xe4]
    1f0b:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r11 + 0x68], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    1f13:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xe4], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    1f1e:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xe4], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1f29:      	vmovss	xmm7, dword ptr [rcx + rax + 0xe4]
    1f32:      	mov	rsi, qword ptr [rsp + 0x40]
    1f37:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rsi + 0x60], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    1f3f:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r15 + 0xe4], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    1f4a:      	mov	r9, qword ptr [rsp + 0x28]
    1f4f:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0x60], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    1f57:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r11 + 0xe4], 0x20 # xmm7 = xmm7[0,1],mem[0],xmm7[3]
    1f62:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rsi + 0x64], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    1f6a:      	vmovss	xmm8, dword ptr [rcx + rdi + 0xe8]
    1f73:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r9 + 0x64], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    1f7b:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rbp + 0xe8], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    1f86:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rsi + 0x68], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    1f8e:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r13 + 0xe8], 0x20 # xmm8 = xmm8[0,1],mem[0],xmm8[3]
    1f99:      	vinsertps	xmm9, xmm5, dword ptr [rcx + r9 + 0x68], 0x30 # xmm9 = xmm5[0,1,2],mem[0]
    1fa1:      	vmovss	xmm5, dword ptr [rcx + rdi + 0xe0]
    1faa:      	vmovss	xmm10, dword ptr [rcx + rax + 0xe8]
    1fb3:      	vinsertps	xmm11, xmm6, dword ptr [rcx + rsi + 0xe4], 0x30 # xmm11 = xmm6[0,1,2],mem[0]
    1fbe:      	vinsertps	xmm6, xmm10, dword ptr [rcx + r15 + 0xe8], 0x10 # xmm6 = xmm10[0],mem[0],xmm10[2,3]
    1fc9:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r9 + 0xe4], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    1fd4:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r11 + 0xe8], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    1fdf:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rsi + 0xe8], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    1fea:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xe0], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    1ff5:      	vinsertps	xmm10, xmm6, dword ptr [rcx + r9 + 0xe8], 0x30 # xmm10 = xmm6[0,1,2],mem[0]
    2000:      	vmovss	xmm12, dword ptr [rcx + rax + 0xe0]
    2009:      	vinsertps	xmm13, xmm5, dword ptr [rcx + r13 + 0xe0], 0x20 # xmm13 = xmm5[0,1],mem[0],xmm5[3]
    2014:      	vinsertf128	ymm5, ymm3, xmm0, 0x1
    201a:      	vinsertf128	ymm6, ymm4, xmm1, 0x1
    2020:      	vinsertps	xmm1, xmm13, dword ptr [rcx + rsi + 0xe0], 0x30 # xmm1 = xmm13[0,1,2],mem[0]
    202b:      	vinsertf128	ymm2, ymm9, xmm2, 0x1
    2031:      	vinsertf128	ymm0, ymm7, xmm11, 0x1
    2037:      	vinsertps	xmm3, xmm12, dword ptr [rcx + r15 + 0xe0], 0x10 # xmm3 = xmm12[0],mem[0],xmm12[2,3]
    2042:      	vmulps	ymm7, ymm2, ymm0
    2046:      	vinsertf128	ymm4, ymm10, xmm8, 0x1
    204c:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r11 + 0xe0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    2057:      	vmulps	ymm8, ymm6, ymm4
    205b:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r9 + 0xe0], 0x30 # xmm3 = xmm3[0,1,2],mem[0]
    2066:      	vinsertf128	ymm1, ymm3, xmm1, 0x1
    206c:      	vmulps	ymm3, ymm5, ymm4
    2070:      	vmovss	xmm9, dword ptr [rcx + rdi + 0xec]
    2079:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rbp + 0xec], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    2084:      	vmulps	ymm10, ymm2, ymm1
    2088:      	vmulps	ymm11, ymm6, ymm1
    208c:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r13 + 0xec], 0x20 # xmm9 = xmm9[0,1],mem[0],xmm9[3]
    2097:      	vsubps	ymm7, ymm7, ymm8
    209c:      	vmulps	ymm8, ymm5, ymm0
    20a0:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rsi + 0xec], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    20ab:      	vsubps	ymm10, ymm3, ymm10
    20b0:      	vmovss	xmm3, dword ptr [rcx + rax + 0xec]
    20b9:      	vinsertps	xmm12, xmm3, dword ptr [rcx + r15 + 0xec], 0x10 # xmm12 = xmm3[0],mem[0],xmm3[2,3]
    20c4:      	vsubps	ymm8, ymm11, ymm8
    20c9:      	vaddps	ymm3, ymm7, ymm7
    20cd:      	vinsertps	xmm11, xmm12, dword ptr [rcx + r11 + 0xec], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    20d8:      	vaddps	ymm7, ymm10, ymm10
    20dd:      	vinsertps	xmm10, xmm11, dword ptr [rcx + r9 + 0xec], 0x30 # xmm10 = xmm11[0,1,2],mem[0]
    20e8:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
    20ee:      	vaddps	ymm8, ymm8, ymm8
    20f3:      	vmulps	ymm10, ymm9, ymm3
    20f7:      	vmulps	ymm11, ymm9, ymm7
    20fb:      	vmulps	ymm9, ymm9, ymm8
    2100:      	vaddps	ymm5, ymm10, ymm5
    2104:      	vaddps	ymm6, ymm11, ymm6
    2108:      	vmulps	ymm10, ymm8, ymm0
    210c:      	vmulps	ymm11, ymm4, ymm7
    2110:      	vaddps	ymm2, ymm9, ymm2
    2114:      	vsubps	ymm9, ymm10, ymm11
    2119:      	vmulps	ymm4, ymm4, ymm3
    211d:      	vmulps	ymm8, ymm8, ymm1
    2121:      	vaddps	ymm5, ymm9, ymm5
    2125:      	mov	rsi, qword ptr [rsp + 0x38]
    212a:      	vmovss	dword ptr [rdx + rsi + 0x48], xmm5
    2130:      	mov	r14, qword ptr [rsp + 0x50]
    2135:      	vextractps	dword ptr [rdx + r14 + 0x48], xmm5, 0x1
    213d:      	vsubps	ymm4, ymm4, ymm8
    2142:      	mov	r9, qword ptr [rsp + 0x80]
    214a:      	vextractps	dword ptr [rdx + r9 + 0x48], xmm5, 0x2
    2152:      	mov	r11, r8
    2155:      	vextractps	dword ptr [rdx + r8 + 0x48], xmm5, 0x3
    215d:      	vextractf128	xmm5, ymm5, 0x1
    2163:      	mov	r8, rbx
    2166:      	vmovss	dword ptr [rdx + rbx + 0x48], xmm5
    216c:      	mov	r15, qword ptr [rsp + 0x58]
    2171:      	vextractps	dword ptr [rdx + r15 + 0x48], xmm5, 0x1
    2179:      	vaddps	ymm4, ymm6, ymm4
    217d:      	mov	rbx, qword ptr [rsp + 0x8]
    2182:      	vextractps	dword ptr [rdx + rbx + 0x48], xmm5, 0x2
    218a:      	vmulps	ymm1, ymm1, ymm7
    218e:      	mov	rdi, qword ptr [rsp + 0x10]
    2193:      	vextractps	dword ptr [rdx + rdi + 0x48], xmm5, 0x3
    219b:      	vmovss	dword ptr [rdx + rsi + 0x4c], xmm4
    21a1:      	vextractps	dword ptr [rdx + r14 + 0x4c], xmm4, 0x1
    21a9:      	vmulps	ymm0, ymm0, ymm3
    21ad:      	vextractps	dword ptr [rdx + r9 + 0x4c], xmm4, 0x2
    21b5:      	vextractf128	xmm3, ymm4, 0x1
    21bb:      	vextractps	dword ptr [rdx + r11 + 0x4c], xmm4, 0x3
    21c3:      	vmovss	dword ptr [rdx + r8 + 0x4c], xmm3
    21ca:      	vextractps	dword ptr [rdx + r15 + 0x4c], xmm3, 0x1
    21d2:      	vsubps	ymm0, ymm1, ymm0
    21d6:      	vextractps	dword ptr [rdx + rbx + 0x4c], xmm3, 0x2
    21de:      	vaddps	ymm0, ymm2, ymm0
    21e2:      	vextractps	dword ptr [rdx + rdi + 0x4c], xmm3, 0x3
    21ea:      	vmovss	dword ptr [rdx + rsi + 0x50], xmm0
    21f0:      	vextractps	dword ptr [rdx + r14 + 0x50], xmm0, 0x1
    21f8:      	vextractps	dword ptr [rdx + r9 + 0x50], xmm0, 0x2
    2200:      	mov	rsi, r9
    2203:      	vextractf128	xmm1, ymm0, 0x1
    2209:      	vextractps	dword ptr [rdx + r11 + 0x50], xmm0, 0x3
    2211:      	vmovss	dword ptr [rdx + r8 + 0x50], xmm1
    2218:      	vextractps	dword ptr [rdx + r15 + 0x50], xmm1, 0x1
    2220:      	vextractps	dword ptr [rdx + rbx + 0x50], xmm1, 0x2
    2228:      	vextractps	dword ptr [rdx + rdi + 0x50], xmm1, 0x3
    2230:      	mov	rax, qword ptr [rsp + 0x60]
    2235:      	vmovss	xmm0, dword ptr [rcx + rax + 0x70]
    223b:      	vmovss	xmm1, dword ptr [rcx + rax + 0x74]
    2241:      	vmovss	xmm2, dword ptr [rcx + rax + 0x78]
    2247:      	vmovss	xmm3, dword ptr [rcx + rax + 0xf0]
    2250:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rbp + 0x70], 0x10 # xmm0 = xmm0[0],mem[0],xmm0[2,3]
    2258:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rbp + 0x74], 0x10 # xmm1 = xmm1[0],mem[0],xmm1[2,3]
    2260:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rbp + 0x78], 0x10 # xmm2 = xmm2[0],mem[0],xmm2[2,3]
    2268:      	vmovss	xmm4, dword ptr [rcx + rax + 0xf4]
    2271:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rbp + 0xf4], 0x10 # xmm4 = xmm4[0],mem[0],xmm4[2,3]
    227c:      	vmovss	xmm5, dword ptr [rcx + rax + 0xf8]
    2285:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rbp + 0xf8], 0x10 # xmm5 = xmm5[0],mem[0],xmm5[2,3]
    2290:      	vinsertps	xmm3, xmm3, dword ptr [rcx + rbp + 0xf0], 0x10 # xmm3 = xmm3[0],mem[0],xmm3[2,3]
    229b:      	vmovss	xmm6, dword ptr [rcx + rax + 0xfc]
    22a4:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rbp + 0xfc], 0x10 # xmm6 = xmm6[0],mem[0],xmm6[2,3]
    22af:      	mov	rax, qword ptr [rsp + 0x30]
    22b4:      	vmovss	xmm7, dword ptr [rcx + rax + 0x70]
    22ba:      	vmovss	xmm8, dword ptr [rcx + rax + 0x74]
    22c0:      	vmovss	xmm9, dword ptr [rcx + rax + 0x78]
    22c6:      	vmovss	xmm10, dword ptr [rcx + rax + 0xf0]
    22cf:      	vmovss	xmm11, dword ptr [rcx + rax + 0xf4]
    22d8:      	vmovss	xmm12, dword ptr [rcx + rax + 0xf8]
    22e1:      	vmovss	xmm13, dword ptr [rcx + rax + 0xfc]
    22ea:      	vinsertps	xmm0, xmm0, dword ptr [rcx + r13 + 0x70], 0x20 # xmm0 = xmm0[0,1],mem[0],xmm0[3]
    22f2:      	vinsertps	xmm1, xmm1, dword ptr [rcx + r13 + 0x74], 0x20 # xmm1 = xmm1[0,1],mem[0],xmm1[3]
    22fa:      	vinsertps	xmm2, xmm2, dword ptr [rcx + r13 + 0x78], 0x20 # xmm2 = xmm2[0,1],mem[0],xmm2[3]
    2302:      	vinsertps	xmm4, xmm4, dword ptr [rcx + r13 + 0xf4], 0x20 # xmm4 = xmm4[0,1],mem[0],xmm4[3]
    230d:      	vinsertps	xmm5, xmm5, dword ptr [rcx + r13 + 0xf8], 0x20 # xmm5 = xmm5[0,1],mem[0],xmm5[3]
    2318:      	vinsertps	xmm3, xmm3, dword ptr [rcx + r13 + 0xf0], 0x20 # xmm3 = xmm3[0,1],mem[0],xmm3[3]
    2323:      	vinsertps	xmm6, xmm6, dword ptr [rcx + r13 + 0xfc], 0x20 # xmm6 = xmm6[0,1],mem[0],xmm6[3]
    232e:      	vinsertps	xmm7, xmm7, dword ptr [rcx + r12 + 0x70], 0x10 # xmm7 = xmm7[0],mem[0],xmm7[2,3]
    2336:      	vinsertps	xmm8, xmm8, dword ptr [rcx + r12 + 0x74], 0x10 # xmm8 = xmm8[0],mem[0],xmm8[2,3]
    233e:      	vinsertps	xmm9, xmm9, dword ptr [rcx + r12 + 0x78], 0x10 # xmm9 = xmm9[0],mem[0],xmm9[2,3]
    2346:      	vinsertps	xmm11, xmm11, dword ptr [rcx + r12 + 0xf4], 0x10 # xmm11 = xmm11[0],mem[0],xmm11[2,3]
    2351:      	vinsertps	xmm12, xmm12, dword ptr [rcx + r12 + 0xf8], 0x10 # xmm12 = xmm12[0],mem[0],xmm12[2,3]
    235c:      	vinsertps	xmm10, xmm10, dword ptr [rcx + r12 + 0xf0], 0x10 # xmm10 = xmm10[0],mem[0],xmm10[2,3]
    2367:      	vinsertps	xmm13, xmm13, dword ptr [rcx + r12 + 0xfc], 0x10 # xmm13 = xmm13[0],mem[0],xmm13[2,3]
    2372:      	mov	rax, qword ptr [rsp + 0x40]
    2377:      	vinsertps	xmm0, xmm0, dword ptr [rcx + rax + 0x70], 0x30 # xmm0 = xmm0[0,1,2],mem[0]
    237f:      	vinsertps	xmm1, xmm1, dword ptr [rcx + rax + 0x74], 0x30 # xmm1 = xmm1[0,1,2],mem[0]
    2387:      	vinsertps	xmm2, xmm2, dword ptr [rcx + rax + 0x78], 0x30 # xmm2 = xmm2[0,1,2],mem[0]
    238f:      	vinsertps	xmm4, xmm4, dword ptr [rcx + rax + 0xf4], 0x30 # xmm4 = xmm4[0,1,2],mem[0]
    239a:      	vinsertps	xmm5, xmm5, dword ptr [rcx + rax + 0xf8], 0x30 # xmm5 = xmm5[0,1,2],mem[0]
    23a5:      	vinsertps	xmm14, xmm3, dword ptr [rcx + rax + 0xf0], 0x30 # xmm14 = xmm3[0,1,2],mem[0]
    23b0:      	vinsertps	xmm3, xmm6, dword ptr [rcx + rax + 0xfc], 0x30 # xmm3 = xmm6[0,1,2],mem[0]
    23bb:      	mov	rax, qword ptr [rsp + 0x78]
    23c0:      	vinsertps	xmm6, xmm7, dword ptr [rcx + rax + 0x70], 0x20 # xmm6 = xmm7[0,1],mem[0],xmm7[3]
    23c8:      	vinsertps	xmm7, xmm8, dword ptr [rcx + rax + 0x74], 0x20 # xmm7 = xmm8[0,1],mem[0],xmm8[3]
    23d0:      	vinsertps	xmm8, xmm9, dword ptr [rcx + rax + 0x78], 0x20 # xmm8 = xmm9[0,1],mem[0],xmm9[3]
    23d8:      	vinsertps	xmm9, xmm11, dword ptr [rcx + rax + 0xf4], 0x20 # xmm9 = xmm11[0,1],mem[0],xmm11[3]
    23e3:      	vinsertps	xmm11, xmm12, dword ptr [rcx + rax + 0xf8], 0x20 # xmm11 = xmm12[0,1],mem[0],xmm12[3]
    23ee:      	vinsertps	xmm10, xmm10, dword ptr [rcx + rax + 0xf0], 0x20 # xmm10 = xmm10[0,1],mem[0],xmm10[3]
    23f9:      	vinsertps	xmm12, xmm13, dword ptr [rcx + rax + 0xfc], 0x20 # xmm12 = xmm13[0,1],mem[0],xmm13[3]
    2404:      	mov	rax, qword ptr [rsp + 0x28]
    2409:      	vinsertps	xmm6, xmm6, dword ptr [rcx + rax + 0x70], 0x30 # xmm6 = xmm6[0,1,2],mem[0]
    2411:      	vinsertps	xmm7, xmm7, dword ptr [rcx + rax + 0x74], 0x30 # xmm7 = xmm7[0,1,2],mem[0]
    2419:      	vinsertps	xmm8, xmm8, dword ptr [rcx + rax + 0x78], 0x30 # xmm8 = xmm8[0,1,2],mem[0]
    2421:      	vinsertps	xmm9, xmm9, dword ptr [rcx + rax + 0xf4], 0x30 # xmm9 = xmm9[0,1,2],mem[0]
    242c:      	vinsertps	xmm11, xmm11, dword ptr [rcx + rax + 0xf8], 0x30 # xmm11 = xmm11[0,1,2],mem[0]
    2437:      	vinsertps	xmm10, xmm10, dword ptr [rcx + rax + 0xf0], 0x30 # xmm10 = xmm10[0,1,2],mem[0]
    2442:      	vinsertps	xmm12, xmm12, dword ptr [rcx + rax + 0xfc], 0x30 # xmm12 = xmm12[0,1,2],mem[0]
    244d:      	mov	r13, qword ptr [rsp + 0x18]
    2452:      	vinsertf128	ymm6, ymm6, xmm0, 0x1
    2458:      	vinsertf128	ymm7, ymm7, xmm1, 0x1
    245e:      	vinsertf128	ymm8, ymm8, xmm2, 0x1
    2464:      	vinsertf128	ymm0, ymm9, xmm4, 0x1
    246a:      	vmulps	ymm2, ymm8, ymm0
    246e:      	vinsertf128	ymm5, ymm11, xmm5, 0x1
    2474:      	vmulps	ymm4, ymm7, ymm5
    2478:      	vmulps	ymm9, ymm6, ymm5
    247c:      	vinsertf128	ymm1, ymm10, xmm14, 0x1
    2482:      	vmulps	ymm10, ymm8, ymm1
    2486:      	vsubps	ymm2, ymm2, ymm4
    248a:      	vsubps	ymm4, ymm9, ymm10
    248f:      	vmulps	ymm9, ymm7, ymm1
    2493:      	vmulps	ymm10, ymm6, ymm0
    2497:      	vsubps	ymm9, ymm9, ymm10
    249c:      	vaddps	ymm2, ymm2, ymm2
    24a0:      	vaddps	ymm4, ymm4, ymm4
    24a4:      	vinsertf128	ymm3, ymm12, xmm3, 0x1
    24aa:      	vaddps	ymm9, ymm9, ymm9
    24af:      	vmulps	ymm10, ymm3, ymm2
    24b3:      	vmulps	ymm11, ymm3, ymm4
    24b7:      	vmulps	ymm3, ymm9, ymm3
    24bb:      	vaddps	ymm6, ymm10, ymm6
    24bf:      	vaddps	ymm7, ymm11, ymm7
    24c3:      	vmulps	ymm10, ymm9, ymm0
    24c7:      	vmulps	ymm11, ymm5, ymm4
    24cb:      	vaddps	ymm3, ymm8, ymm3
    24cf:      	vsubps	ymm8, ymm10, ymm11
    24d4:      	vmulps	ymm5, ymm5, ymm2
    24d8:      	vmulps	ymm9, ymm9, ymm1
    24dc:      	vaddps	ymm6, ymm8, ymm6
    24e0:      	mov	r10, qword ptr [rsp + 0x38]
    24e5:      	vmovss	dword ptr [rdx + r10 + 0x54], xmm6
    24ec:      	vextractps	dword ptr [rdx + r14 + 0x54], xmm6, 0x1
    24f4:      	vsubps	ymm5, ymm5, ymm9
    24f9:      	vextractps	dword ptr [rdx + r9 + 0x54], xmm6, 0x2
    2501:      	vextractps	dword ptr [rdx + r11 + 0x54], xmm6, 0x3
    2509:      	vextractf128	xmm6, ymm6, 0x1
    250f:      	mov	r8, qword ptr [rsp + 0x20]
    2514:      	vmovss	dword ptr [rdx + r8 + 0x54], xmm6
    251b:      	mov	r9, qword ptr [rsp + 0x58]
    2520:      	vextractps	dword ptr [rdx + r9 + 0x54], xmm6, 0x1
    2528:      	vaddps	ymm5, ymm7, ymm5
    252c:      	vextractps	dword ptr [rdx + rbx + 0x54], xmm6, 0x2
    2534:      	vmulps	ymm1, ymm1, ymm4
    2538:      	mov	rdi, qword ptr [rsp + 0x10]
    253d:      	vextractps	dword ptr [rdx + rdi + 0x54], xmm6, 0x3
    2545:      	vmovss	dword ptr [rdx + r10 + 0x58], xmm5
    254c:      	vextractps	dword ptr [rdx + r14 + 0x58], xmm5, 0x1
    2554:      	vmulps	ymm0, ymm0, ymm2
    2558:      	vextractps	dword ptr [rdx + rsi + 0x58], xmm5, 0x2
    2560:      	vextractf128	xmm2, ymm5, 0x1
    2566:      	vextractps	dword ptr [rdx + r11 + 0x58], xmm5, 0x3
    256e:      	vmovss	dword ptr [rdx + r8 + 0x58], xmm2
    2575:      	vextractps	dword ptr [rdx + r9 + 0x58], xmm2, 0x1
    257d:      	vsubps	ymm0, ymm1, ymm0
    2581:      	vextractps	dword ptr [rdx + rbx + 0x58], xmm2, 0x2
    2589:      	vaddps	ymm0, ymm3, ymm0
    258d:      	vextractps	dword ptr [rdx + rdi + 0x58], xmm2, 0x3
    2595:      	vmovss	dword ptr [rdx + r10 + 0x5c], xmm0
    259c:      	vextractps	dword ptr [rdx + r14 + 0x5c], xmm0, 0x1
    25a4:      	vextractps	dword ptr [rdx + rsi + 0x5c], xmm0, 0x2
    25ac:      	vextractps	dword ptr [rdx + r11 + 0x5c], xmm0, 0x3
    25b4:      	vextractf128	xmm0, ymm0, 0x1
    25ba:      	vmovss	dword ptr [rdx + r8 + 0x5c], xmm0
    25c1:      	vextractps	dword ptr [rdx + r9 + 0x5c], xmm0, 0x1
    25c9:      	vextractps	dword ptr [rdx + rbx + 0x5c], xmm0, 0x2
    25d1:      	vextractps	dword ptr [rdx + rdi + 0x5c], xmm0, 0x3
    25d9:      	add	r13, 0x8
    25dd:      	cmp	r13, qword ptr [rsp + 0x48]
    25e2:      	jne	0x6f0 <mag_rotate_Quatf8_independent+0x6f0>
    25e8:      	mov	r8, qword ptr [rsp + 0x88]
    25f0:      	cmp	r8, qword ptr [rsp + 0x48]
    25f5:      	je	0x66d <mag_rotate_Quatf8_independent+0x66d>
    25fb:      	jmp	0xa3 <mag_rotate_Quatf8_independent+0xa3>

0000000000000000 <dex_slerp_member_transition_Quatf_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r12
       6:      	push	rsi
       7:      	push	rdi
       8:      	push	rbx
       9:      	sub	rsp, 0xc8
      10:      	vmovaps	xmmword ptr [rsp + 0xb0], xmm15
      19:      	vmovaps	xmmword ptr [rsp + 0xa0], xmm14
      22:      	vmovaps	xmmword ptr [rsp + 0x90], xmm13
      2b:      	vmovaps	xmmword ptr [rsp + 0x80], xmm12
      34:      	vmovaps	xmmword ptr [rsp + 0x70], xmm11
      3a:      	vmovaps	xmmword ptr [rsp + 0x60], xmm10
      40:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      46:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      4c:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      52:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      58:      	test	r8, r8
      5b:      	je	0x1e5 <dex_slerp_member_transition_Quatf_independent+0x1e5>
      61:      	mov	rsi, r8
      64:      	mov	rdi, rdx
      67:      	mov	rbx, rcx
      6a:      	add	rbx, 0x20
      6e:      	vbroadcastss	xmm10, dword ptr [rip] # 0x77 <dex_slerp_member_transition_Quatf_independent+0x77>
		0000000000000073:  IMAGE_REL_AMD64_REL32	__real@80000000
      77:      	vmovss	xmm4, dword ptr [rip]   # 0x7f <dex_slerp_member_transition_Quatf_independent+0x7f>
		000000000000007b:  IMAGE_REL_AMD64_REL32	__real@bf800000
      7f:      	vmovss	xmm9, dword ptr [rip]   # 0x87 <dex_slerp_member_transition_Quatf_independent+0x87>
		0000000000000083:  IMAGE_REL_AMD64_REL32	__real@3f800000
      87:      	vbroadcastss	xmm15, dword ptr [rip] # 0x90 <dex_slerp_member_transition_Quatf_independent+0x90>
		000000000000008c:  IMAGE_REL_AMD64_REL32	__real@3f800000
      90:      	vmovss	xmm7, dword ptr [rip]   # 0x98 <dex_slerp_member_transition_Quatf_independent+0x98>
		0000000000000094:  IMAGE_REL_AMD64_REL32	__real@3f7fdf3b
      98:      	vmovss	xmm14, dword ptr [rip]  # 0xa0 <dex_slerp_member_transition_Quatf_independent+0xa0>
		000000000000009c:  IMAGE_REL_AMD64_REL32	__real@34000000
      a0:      	mov	r14, qword ptr [rip]    # 0xa7 <dex_slerp_member_transition_Quatf_independent+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	__imp_acosf
      a7:      	mov	r15, qword ptr [rip]    # 0xae <dex_slerp_member_transition_Quatf_independent+0xae>
		00000000000000aa:  IMAGE_REL_AMD64_REL32	__imp_sinf
      ae:      	mov	r12, qword ptr [rip]    # 0xb5 <dex_slerp_member_transition_Quatf_independent+0xb5>
		00000000000000b1:  IMAGE_REL_AMD64_REL32	__imp_cosf
      b5:      	jmp	0x111 <dex_slerp_member_transition_Quatf_independent+0x111>
      b7:      	nop	word ptr [rax + rax]
      c0:      	vsubps	xmm0, xmm13, xmm11
      c5:      	vbroadcastss	xmm1, xmm8
      ca:      	vmulps	xmm0, xmm1, xmm0
      ce:      	vaddps	xmm0, xmm11, xmm0
      d2:      	vmulps	xmm1, xmm0, xmm0
      d6:      	vshufpd	xmm2, xmm1, xmm1, 0x1   # xmm2 = xmm1[1,0]
      db:      	vaddps	xmm1, xmm1, xmm2
      df:      	vmovshdup	xmm2, xmm1      # xmm2 = xmm1[1,1,3,3]
      e3:      	vaddss	xmm1, xmm1, xmm2
      e7:      	vsqrtss	xmm1, xmm1, xmm1
      eb:      	vaddss	xmm1, xmm14, xmm1
      ef:      	vdivss	xmm1, xmm9, xmm1
      f3:      	vbroadcastss	xmm1, xmm1
      f8:      	vmulps	xmm0, xmm0, xmm1
      fc:      	vmovaps	xmmword ptr [rdi], xmm0
     100:      	add	rbx, 0x30
     104:      	add	rdi, 0x10
     108:      	dec	rsi
     10b:      	je	0x1e5 <dex_slerp_member_transition_Quatf_independent+0x1e5>
     111:      	vmovaps	xmm11, xmmword ptr [rbx]
     115:      	vmovaps	xmm13, xmmword ptr [rbx - 0x10]
     11a:      	vmulps	xmm0, xmm11, xmm13
     11f:      	vshufps	xmm1, xmm0, xmm0, 0xff  # xmm1 = xmm0[3,3,3,3]
     124:      	vshufpd	xmm2, xmm0, xmm0, 0x1   # xmm2 = xmm0[1,0]
     129:      	vmovshdup	xmm3, xmm0      # xmm3 = xmm0[1,1,3,3]
     12d:      	vaddss	xmm0, xmm0, xmm3
     131:      	vaddss	xmm0, xmm0, xmm2
     135:      	vaddss	xmm0, xmm0, xmm1
     139:      	vxorps	xmm1, xmm10, xmm0
     13d:      	vucomiss	xmm1, xmm0
     141:      	jbe	0x148 <dex_slerp_member_transition_Quatf_independent+0x148>
     143:      	vxorps	xmm13, xmm13, xmm10
     148:      	vmovss	xmm8, dword ptr [rbx - 0x20]
     14d:      	vmaxss	xmm0, xmm1, xmm0
     151:      	vmaxss	xmm1, xmm4, xmm0
     155:      	vcmpltss	xmm0, xmm9, xmm0
     15a:      	vblendvps	xmm6, xmm1, xmm15, xmm0
     160:      	vucomiss	xmm6, xmm7
     164:      	ja	0xc0 <dex_slerp_member_transition_Quatf_independent+0xc0>
     16a:      	vmovaps	xmm0, xmm6
     16e:      	call	r14
     171:      	vmovaps	xmm7, xmm0
     175:      	vmulss	xmm8, xmm8, xmm0
     179:      	vmovaps	xmm0, xmm8
     17d:      	call	r15
     180:      	vmovaps	xmm12, xmm10
     185:      	vmovaps	xmm10, xmm9
     18a:      	vmovaps	xmm9, xmm0
     18e:      	vmovaps	xmm0, xmm7
     192:      	call	r15
     195:      	vmovaps	xmm7, xmm0
     199:      	vmovaps	xmm0, xmm8
     19d:      	call	r12
     1a0:      	vmovss	xmm4, dword ptr [rip]   # 0x1a8 <dex_slerp_member_transition_Quatf_independent+0x1a8>
		00000000000001a4:  IMAGE_REL_AMD64_REL32	__real@bf800000
     1a8:      	vmulss	xmm1, xmm9, xmm6
     1ac:      	vdivss	xmm1, xmm1, xmm7
     1b0:      	vsubss	xmm0, xmm0, xmm1
     1b4:      	vdivss	xmm1, xmm9, xmm7
     1b8:      	vmovaps	xmm9, xmm10
     1bd:      	vmovaps	xmm10, xmm12
     1c2:      	vmovss	xmm7, dword ptr [rip]   # 0x1ca <dex_slerp_member_transition_Quatf_independent+0x1ca>
		00000000000001c6:  IMAGE_REL_AMD64_REL32	__real@3f7fdf3b
     1ca:      	vbroadcastss	xmm0, xmm0
     1cf:      	vmulps	xmm0, xmm11, xmm0
     1d3:      	vbroadcastss	xmm1, xmm1
     1d8:      	vmulps	xmm1, xmm13, xmm1
     1dc:      	vaddps	xmm0, xmm1, xmm0
     1e0:      	jmp	0xd2 <dex_slerp_member_transition_Quatf_independent+0xd2>
     1e5:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     1eb:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     1f1:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     1f7:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     1fd:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     203:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     209:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     212:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     21b:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     224:      	vmovaps	xmm15, xmmword ptr [rsp + 0xb0]
     22d:      	add	rsp, 0xc8
     234:      	pop	rbx
     235:      	pop	rdi
     236:      	pop	rsi
     237:      	pop	r12
     239:      	pop	r14
     23b:      	pop	r15
     23d:      	ret

0000000000000000 <mag_slerp_member_transition_Quatf_independent>:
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
      50:      	je	0x15d <mag_slerp_member_transition_Quatf_independent+0x15d>
      56:      	mov	rsi, r8
      59:      	mov	rdi, rdx
      5c:      	mov	rbx, rcx
      5f:      	vxorps	xmm8, xmm8, xmm8
      64:      	vbroadcastss	xmm9, dword ptr [rip] # 0x6d <mag_slerp_member_transition_Quatf_independent+0x6d>
		0000000000000069:  IMAGE_REL_AMD64_REL32	__real@80000000
      6d:      	vbroadcastss	xmm10, dword ptr [rip] # 0x76 <mag_slerp_member_transition_Quatf_independent+0x76>
		0000000000000072:  IMAGE_REL_AMD64_REL32	__real@7fffffff
      76:      	vmovss	xmm11, dword ptr [rip]  # 0x7e <mag_slerp_member_transition_Quatf_independent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	__real@3f7fff58
      7e:      	mov	r14, qword ptr [rip]    # 0x85 <mag_slerp_member_transition_Quatf_independent+0x85>
		0000000000000081:  IMAGE_REL_AMD64_REL32	__imp_acosf
      85:      	vmovss	xmm12, dword ptr [rip]  # 0x8d <mag_slerp_member_transition_Quatf_independent+0x8d>
		0000000000000089:  IMAGE_REL_AMD64_REL32	__real@3f800000
      8d:      	mov	r15, qword ptr [rip]    # 0x94 <mag_slerp_member_transition_Quatf_independent+0x94>
		0000000000000090:  IMAGE_REL_AMD64_REL32	__imp_sinf
      94:      	jmp	0xf6 <mag_slerp_member_transition_Quatf_independent+0xf6>
      96:      	nop	word ptr cs:[rax + rax]
      a0:      	call	r14
      a3:      	vmovaps	xmm6, xmm0
      a7:      	vsubss	xmm0, xmm12, xmm14
      ac:      	vmulss	xmm0, xmm0, xmm6
      b0:      	call	r15
      b3:      	vmovaps	xmm7, xmm0
      b7:      	vmulss	xmm0, xmm14, xmm6
      bb:      	call	r15
      be:      	vbroadcastss	xmm1, xmm7
      c3:      	vmulps	xmm1, xmm13, xmm1
      c7:      	vbroadcastss	xmm0, xmm0
      cc:      	vmulps	xmm0, xmm0, xmmword ptr [rbx + 0x4]
      d1:      	vaddps	xmm7, xmm1, xmm0
      d5:      	vmovaps	xmm0, xmm6
      d9:      	call	r15
      dc:      	vbroadcastss	xmm0, xmm0
      e1:      	vdivps	xmm0, xmm7, xmm0
      e5:      	vmovups	xmmword ptr [rdi], xmm0
      e9:      	add	rbx, 0x24
      ed:      	add	rdi, 0x10
      f1:      	dec	rsi
      f4:      	je	0x15d <mag_slerp_member_transition_Quatf_independent+0x15d>
      f6:      	vmovups	xmm13, xmmword ptr [rbx + 0x14]
      fb:      	vmovups	xmm1, xmmword ptr [rbx + 0x4]
     100:      	vmulps	xmm0, xmm13, xmm1
     104:      	vaddss	xmm2, xmm8, xmm0
     108:      	vmovshdup	xmm3, xmm0      # xmm3 = xmm0[1,1,3,3]
     10c:      	vaddss	xmm2, xmm2, xmm3
     110:      	vshufpd	xmm3, xmm0, xmm0, 0x1   # xmm3 = xmm0[1,0]
     115:      	vaddss	xmm2, xmm2, xmm3
     119:      	vshufps	xmm0, xmm0, xmm0, 0xff  # xmm0 = xmm0[3,3,3,3]
     11e:      	vaddss	xmm0, xmm2, xmm0
     122:      	vucomiss	xmm8, xmm0
     126:      	jbe	0x12d <mag_slerp_member_transition_Quatf_independent+0x12d>
     128:      	vxorps	xmm13, xmm13, xmm9
     12d:      	vmovss	xmm14, dword ptr [rbx]
     131:      	vandps	xmm0, xmm10, xmm0
     135:      	vucomiss	xmm0, xmm11
     13a:      	jb	0xa0 <mag_slerp_member_transition_Quatf_independent+0xa0>
     140:      	vsubss	xmm0, xmm12, xmm14
     145:      	vbroadcastss	xmm0, xmm0
     14a:      	vmulps	xmm0, xmm13, xmm0
     14e:      	vbroadcastss	xmm2, xmm14
     153:      	vmulps	xmm1, xmm2, xmm1
     157:      	vaddps	xmm0, xmm1, xmm0
     15b:      	jmp	0xe5 <mag_slerp_member_transition_Quatf_independent+0xe5>
     15d:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     163:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     169:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     16f:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     175:      	vmovaps	xmm10, xmmword ptr [rsp + 0x60]
     17b:      	vmovaps	xmm11, xmmword ptr [rsp + 0x70]
     181:      	vmovaps	xmm12, xmmword ptr [rsp + 0x80]
     18a:      	vmovaps	xmm13, xmmword ptr [rsp + 0x90]
     193:      	vmovaps	xmm14, xmmword ptr [rsp + 0xa0]
     19c:      	add	rsp, 0xb0
     1a3:      	pop	rbx
     1a4:      	pop	rdi
     1a5:      	pop	rsi
     1a6:      	pop	r14
     1a8:      	pop	r15
     1aa:      	ret

0000000000000000 <dex_slerp_static_near_Quatd_independent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0xd0
       a:      	vmovapd	xmmword ptr [rsp + 0xc0], xmm14
      13:      	vmovapd	xmmword ptr [rsp + 0xb0], xmm13
      1c:      	vmovapd	xmmword ptr [rsp + 0xa0], xmm12
      25:      	vmovapd	xmmword ptr [rsp + 0x90], xmm11
      2e:      	vmovapd	xmmword ptr [rsp + 0x80], xmm10
      37:      	vmovapd	xmmword ptr [rsp + 0x70], xmm9
      3d:      	vmovapd	xmmword ptr [rsp + 0x60], xmm8
      43:      	vmovapd	xmmword ptr [rsp + 0x50], xmm7
      49:      	vmovapd	xmmword ptr [rsp + 0x40], xmm6
      4f:      	test	r8, r8
      52:      	je	0x1bf <dex_slerp_static_near_Quatd_independent+0x1bf>
      58:      	mov	rsi, r8
      5b:      	mov	rdi, rdx
      5e:      	mov	rbx, rcx
      61:      	add	rbx, 0x40
      65:      	vbroadcastsd	ymm4, qword ptr [rip] # 0x6e <dex_slerp_static_near_Quatd_independent+0x6e>
		000000000000006a:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      6e:      	vmovsd	xmm10, qword ptr [rip]  # 0x76 <dex_slerp_static_near_Quatd_independent+0x76>
		0000000000000072:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      76:      	vmovsd	xmm11, qword ptr [rip]  # 0x7e <dex_slerp_static_near_Quatd_independent+0x7e>
		000000000000007a:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      7e:      	vmovddup	xmm12, qword ptr [rip]  # xmm12 = mem[0,0]
                                                # 0x86 <dex_slerp_static_near_Quatd_independent+0x86>
		0000000000000082:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      86:      	vmovsd	xmm13, qword ptr [rip]  # 0x8e <dex_slerp_static_near_Quatd_independent+0x8e>
		000000000000008a:  IMAGE_REL_AMD64_REL32	__real@3feffbe76c8b4396
      8e:      	vmovsd	xmm14, qword ptr [rip]  # 0x96 <dex_slerp_static_near_Quatd_independent+0x96>
		0000000000000092:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      96:      	jmp	0xf2 <dex_slerp_static_near_Quatd_independent+0xf2>
      98:      	nop	dword ptr [rax + rax]
      a0:      	vsubpd	ymm0, ymm5, ymm0
      a4:      	vbroadcastsd	ymm1, xmm8
      a9:      	vmulpd	ymm0, ymm1, ymm0
      ad:      	vaddpd	ymm0, ymm0, ymmword ptr [rbx]
      b1:      	vmulpd	ymm1, ymm0, ymm0
      b5:      	vextractf128	xmm2, ymm1, 0x1
      bb:      	vaddpd	xmm1, xmm1, xmm2
      bf:      	vshufpd	xmm2, xmm1, xmm1, 0x1   # xmm2 = xmm1[1,0]
      c4:      	vaddsd	xmm1, xmm1, xmm2
      c8:      	vsqrtsd	xmm1, xmm1, xmm1
      cc:      	vaddsd	xmm1, xmm14, xmm1
      d0:      	vdivsd	xmm1, xmm11, xmm1
      d4:      	vbroadcastsd	ymm1, xmm1
      d9:      	vmulpd	ymm0, ymm0, ymm1
      dd:      	vmovapd	ymmword ptr [rdi], ymm0
      e1:      	add	rbx, 0x60
      e5:      	add	rdi, 0x20
      e9:      	dec	rsi
      ec:      	je	0x1bf <dex_slerp_static_near_Quatd_independent+0x1bf>
      f2:      	vmovapd	ymm0, ymmword ptr [rbx]
      f6:      	vmovapd	ymm5, ymmword ptr [rbx - 0x20]
      fb:      	vmulpd	ymm1, ymm0, ymm5
      ff:      	vextractf128	xmm2, ymm1, 0x1
     105:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     10a:      	vaddsd	xmm1, xmm1, xmm3
     10e:      	vaddsd	xmm1, xmm1, xmm2
     112:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
     117:      	vaddsd	xmm1, xmm1, xmm2
     11b:      	vxorpd	xmm2, xmm1, xmm4
     11f:      	vucomisd	xmm2, xmm1
     123:      	jbe	0x129 <dex_slerp_static_near_Quatd_independent+0x129>
     125:      	vxorpd	ymm5, ymm5, ymm4
     129:      	vmovsd	xmm8, qword ptr [rbx - 0x40]
     12e:      	vmaxsd	xmm1, xmm2, xmm1
     132:      	vmaxsd	xmm2, xmm10, xmm1
     136:      	vcmpltsd	xmm1, xmm11, xmm1
     13b:      	vblendvpd	xmm6, xmm2, xmm12, xmm1
     141:      	vucomisd	xmm6, xmm13
     146:      	ja	0xa0 <dex_slerp_static_near_Quatd_independent+0xa0>
     14c:      	vmovapd	xmm0, xmm6
     150:      	vmovupd	ymmword ptr [rsp + 0x20], ymm5
     156:      	vzeroupper
     159:      	call	0x15e <dex_slerp_static_near_Quatd_independent+0x15e>
		000000000000015a:  IMAGE_REL_AMD64_REL32	acos
     15e:      	vmovapd	xmm7, xmm0
     162:      	vmulsd	xmm8, xmm8, xmm0
     166:      	vmovapd	xmm0, xmm8
     16a:      	call	0x16f <dex_slerp_static_near_Quatd_independent+0x16f>
		000000000000016b:  IMAGE_REL_AMD64_REL32	sin
     16f:      	vmovapd	xmm9, xmm0
     173:      	vmovapd	xmm0, xmm7
     177:      	call	0x17c <dex_slerp_static_near_Quatd_independent+0x17c>
		0000000000000178:  IMAGE_REL_AMD64_REL32	sin
     17c:      	vmovapd	xmm7, xmm0
     180:      	vmovapd	xmm0, xmm8
     184:      	call	0x189 <dex_slerp_static_near_Quatd_independent+0x189>
		0000000000000185:  IMAGE_REL_AMD64_REL32	cos
     189:      	vbroadcastsd	ymm4, qword ptr [rip] # 0x192 <dex_slerp_static_near_Quatd_independent+0x192>
		000000000000018e:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
     192:      	vmulsd	xmm1, xmm9, xmm6
     196:      	vdivsd	xmm1, xmm1, xmm7
     19a:      	vsubsd	xmm0, xmm0, xmm1
     19e:      	vdivsd	xmm1, xmm9, xmm7
     1a2:      	vbroadcastsd	ymm0, xmm0
     1a7:      	vmulpd	ymm0, ymm0, ymmword ptr [rbx]
     1ab:      	vbroadcastsd	ymm1, xmm1
     1b0:      	vmulpd	ymm1, ymm1, ymmword ptr [rsp + 0x20]
     1b6:      	vaddpd	ymm0, ymm1, ymm0
     1ba:      	jmp	0xb1 <dex_slerp_static_near_Quatd_independent+0xb1>
     1bf:      	vmovaps	xmm6, xmmword ptr [rsp + 0x40]
     1c5:      	vmovaps	xmm7, xmmword ptr [rsp + 0x50]
     1cb:      	vmovaps	xmm8, xmmword ptr [rsp + 0x60]
     1d1:      	vmovaps	xmm9, xmmword ptr [rsp + 0x70]
     1d7:      	vmovaps	xmm10, xmmword ptr [rsp + 0x80]
     1e0:      	vmovaps	xmm11, xmmword ptr [rsp + 0x90]
     1e9:      	vmovaps	xmm12, xmmword ptr [rsp + 0xa0]
     1f2:      	vmovaps	xmm13, xmmword ptr [rsp + 0xb0]
     1fb:      	vmovaps	xmm14, xmmword ptr [rsp + 0xc0]
     204:      	add	rsp, 0xd0
     20b:      	pop	rbx
     20c:      	pop	rdi
     20d:      	pop	rsi
     20e:      	vzeroupper
     211:      	ret

0000000000000000 <mag_slerp_static_near_Quatd_independent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0xd0
       a:      	vmovapd	xmmword ptr [rsp + 0xc0], xmm12
      13:      	vmovapd	xmmword ptr [rsp + 0xb0], xmm11
      1c:      	vmovapd	xmmword ptr [rsp + 0xa0], xmm10
      25:      	vmovapd	xmmword ptr [rsp + 0x90], xmm9
      2e:      	vmovapd	xmmword ptr [rsp + 0x80], xmm8
      37:      	vmovapd	xmmword ptr [rsp + 0x70], xmm7
      3d:      	vmovapd	xmmword ptr [rsp + 0x60], xmm6
      43:      	test	r8, r8
      46:      	je	0x172 <mag_slerp_static_near_Quatd_independent+0x172>
      4c:      	mov	rsi, r8
      4f:      	mov	rdi, rdx
      52:      	mov	rbx, rcx
      55:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x5e <mag_slerp_static_near_Quatd_independent+0x5e>
		000000000000005a:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      5e:      	vmovupd	ymmword ptr [rsp + 0x40], ymm0
      64:      	vxorpd	xmm8, xmm8, xmm8
      69:      	vmovddup	xmm9, qword ptr [rip]   # xmm9 = mem[0,0]
                                                # 0x71 <mag_slerp_static_near_Quatd_independent+0x71>
		000000000000006d:  IMAGE_REL_AMD64_REL32	__real@7fffffffffffffff
      71:      	vmovsd	xmm10, qword ptr [rip]  # 0x79 <mag_slerp_static_near_Quatd_independent+0x79>
		0000000000000075:  IMAGE_REL_AMD64_REL32	__real@3fefffffffffffa6
      79:      	vmovsd	xmm11, qword ptr [rip]  # 0x81 <mag_slerp_static_near_Quatd_independent+0x81>
		000000000000007d:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      81:      	jmp	0x108 <mag_slerp_static_near_Quatd_independent+0x108>
      86:      	nop	word ptr cs:[rax + rax]
      90:      	vmovupd	ymmword ptr [rsp + 0x20], ymm4
      96:      	vzeroupper
      99:      	call	0x9e <mag_slerp_static_near_Quatd_independent+0x9e>
		000000000000009a:  IMAGE_REL_AMD64_REL32	acos
      9e:      	vmovapd	xmm6, xmm0
      a2:      	vsubsd	xmm0, xmm11, xmm12
      a7:      	vmulsd	xmm0, xmm0, xmm6
      ab:      	call	0xb0 <mag_slerp_static_near_Quatd_independent+0xb0>
		00000000000000ac:  IMAGE_REL_AMD64_REL32	sin
      b0:      	vmovapd	xmm7, xmm0
      b4:      	vmulsd	xmm0, xmm12, xmm6
      b8:      	call	0xbd <mag_slerp_static_near_Quatd_independent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	sin
      bd:      	vbroadcastsd	ymm1, xmm7
      c2:      	vmulpd	ymm1, ymm1, ymmword ptr [rsp + 0x20]
      c8:      	vbroadcastsd	ymm0, xmm0
      cd:      	vmulpd	ymm0, ymm0, ymmword ptr [rbx + 0x8]
      d2:      	vaddpd	ymm0, ymm1, ymm0
      d6:      	vmovupd	ymmword ptr [rsp + 0x20], ymm0
      dc:      	vmovapd	xmm0, xmm6
      e0:      	vzeroupper
      e3:      	call	0xe8 <mag_slerp_static_near_Quatd_independent+0xe8>
		00000000000000e4:  IMAGE_REL_AMD64_REL32	sin
      e8:      	vbroadcastsd	ymm0, xmm0
      ed:      	vmovupd	ymm1, ymmword ptr [rsp + 0x20]
      f3:      	vdivpd	ymm0, ymm1, ymm0
      f7:      	vmovupd	ymmword ptr [rdi], ymm0
      fb:      	add	rbx, 0x48
      ff:      	add	rdi, 0x20
     103:      	dec	rsi
     106:      	je	0x172 <mag_slerp_static_near_Quatd_independent+0x172>
     108:      	vmovupd	ymm4, ymmword ptr [rbx + 0x28]
     10d:      	vmovupd	ymm1, ymmword ptr [rbx + 0x8]
     112:      	vmulpd	ymm0, ymm1, ymm4
     116:      	vaddsd	xmm2, xmm8, xmm0
     11a:      	vshufpd	xmm3, xmm0, xmm0, 0x1   # xmm3 = xmm0[1,0]
     11f:      	vaddsd	xmm2, xmm2, xmm3
     123:      	vextractf128	xmm0, ymm0, 0x1
     129:      	vaddsd	xmm2, xmm2, xmm0
     12d:      	vshufpd	xmm0, xmm0, xmm0, 0x1   # xmm0 = xmm0[1,0]
     132:      	vaddsd	xmm0, xmm2, xmm0
     136:      	vucomisd	xmm8, xmm0
     13a:      	jbe	0x142 <mag_slerp_static_near_Quatd_independent+0x142>
     13c:      	vxorpd	ymm4, ymm4, ymmword ptr [rsp + 0x40]
     142:      	vmovsd	xmm12, qword ptr [rbx]
     146:      	vandpd	xmm0, xmm9, xmm0
     14a:      	vucomisd	xmm0, xmm10
     14f:      	jb	0x90 <mag_slerp_static_near_Quatd_independent+0x90>
     155:      	vsubsd	xmm0, xmm11, xmm12
     15a:      	vbroadcastsd	ymm0, xmm0
     15f:      	vmulpd	ymm0, ymm0, ymm4
     163:      	vbroadcastsd	ymm2, xmm12
     168:      	vmulpd	ymm1, ymm2, ymm1
     16c:      	vaddpd	ymm0, ymm1, ymm0
     170:      	jmp	0xf7 <mag_slerp_static_near_Quatd_independent+0xf7>
     172:      	vmovaps	xmm6, xmmword ptr [rsp + 0x60]
     178:      	vmovaps	xmm7, xmmword ptr [rsp + 0x70]
     17e:      	vmovaps	xmm8, xmmword ptr [rsp + 0x80]
     187:      	vmovaps	xmm9, xmmword ptr [rsp + 0x90]
     190:      	vmovaps	xmm10, xmmword ptr [rsp + 0xa0]
     199:      	vmovaps	xmm11, xmmword ptr [rsp + 0xb0]
     1a2:      	vmovaps	xmm12, xmmword ptr [rsp + 0xc0]
     1ab:      	add	rsp, 0xd0
     1b2:      	pop	rbx
     1b3:      	pop	rdi
     1b4:      	pop	rsi
     1b5:      	vzeroupper
     1b8:      	ret

0000000000000000 <dex_slerp_static_near_Quatd_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0x100
       a:      	vmovapd	xmmword ptr [rsp + 0xf0], xmm15
      13:      	vmovapd	xmmword ptr [rsp + 0xe0], xmm14
      1c:      	vmovapd	xmmword ptr [rsp + 0xd0], xmm13
      25:      	vmovapd	xmmword ptr [rsp + 0xc0], xmm12
      2e:      	vmovapd	xmmword ptr [rsp + 0xb0], xmm11
      37:      	vmovapd	xmmword ptr [rsp + 0xa0], xmm10
      40:      	vmovapd	xmmword ptr [rsp + 0x90], xmm9
      49:      	vmovapd	xmmword ptr [rsp + 0x80], xmm8
      52:      	vmovapd	xmmword ptr [rsp + 0x70], xmm7
      58:      	vmovapd	xmmword ptr [rsp + 0x60], xmm6
      5e:      	mov	rsi, rdx
      61:      	test	r8, r8
      64:      	je	0x229 <dex_slerp_static_near_Quatd_dependent+0x229>
      6a:      	mov	rdi, r8
      6d:      	mov	rbx, rcx
      70:      	add	rbx, 0x40
      74:      	vmovsd	xmm0, qword ptr [rip]   # 0x7c <dex_slerp_static_near_Quatd_dependent+0x7c>
		0000000000000078:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      7c:      	vmovsd	xmm4, qword ptr [rip]   # 0x84 <dex_slerp_static_near_Quatd_dependent+0x84>
		0000000000000080:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      84:      	vbroadcastsd	ymm5, qword ptr [rip] # 0x8d <dex_slerp_static_near_Quatd_dependent+0x8d>
		0000000000000089:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      8d:      	vmovsd	xmm7, qword ptr [rip]   # 0x95 <dex_slerp_static_near_Quatd_dependent+0x95>
		0000000000000091:  IMAGE_REL_AMD64_REL32	__real@bff0000000000000
      95:      	vmovsd	xmm12, qword ptr [rip]  # 0x9d <dex_slerp_static_near_Quatd_dependent+0x9d>
		0000000000000099:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      9d:      	vmovddup	xmm9, qword ptr [rip]   # xmm9 = mem[0,0]
                                                # 0xa5 <dex_slerp_static_near_Quatd_dependent+0xa5>
		00000000000000a1:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      a5:      	vmovsd	xmm11, qword ptr [rip]  # 0xad <dex_slerp_static_near_Quatd_dependent+0xad>
		00000000000000a9:  IMAGE_REL_AMD64_REL32	__real@3feffbe76c8b4396
      ad:      	vmovsd	xmm13, qword ptr [rip]  # 0xb5 <dex_slerp_static_near_Quatd_dependent+0xb5>
		00000000000000b1:  IMAGE_REL_AMD64_REL32	__real@3cb0000000000000
      b5:      	vmovddup	xmm10, qword ptr [rip]  # xmm10 = mem[0,0]
                                                # 0xbd <dex_slerp_static_near_Quatd_dependent+0xbd>
		00000000000000b9:  IMAGE_REL_AMD64_REL32	__real@7fffffffffffffff
      bd:      	jmp	0x10f <dex_slerp_static_near_Quatd_dependent+0x10f>
      bf:      	nop
      c0:      	vsubpd	ymm0, ymm15, ymm14
      c5:      	vbroadcastsd	ymm1, xmm8
      ca:      	vmulpd	ymm0, ymm1, ymm0
      ce:      	vaddpd	ymm0, ymm14, ymm0
      d2:      	vmulpd	ymm1, ymm0, ymm0
      d6:      	vextractf128	xmm2, ymm1, 0x1
      dc:      	vaddpd	xmm1, xmm1, xmm2
      e0:      	vshufpd	xmm2, xmm1, xmm1, 0x1   # xmm2 = xmm1[1,0]
      e5:      	vaddsd	xmm1, xmm1, xmm2
      e9:      	vsqrtsd	xmm1, xmm1, xmm1
      ed:      	vaddsd	xmm1, xmm13, xmm1
      f1:      	vdivsd	xmm1, xmm12, xmm1
      f5:      	vbroadcastsd	ymm1, xmm1
      fa:      	vmulpd	ymm1, ymm0, ymm1
      fe:      	vandpd	xmm0, xmm10, xmm1
     102:      	add	rbx, 0x60
     106:      	dec	rdi
     109:      	je	0x231 <dex_slerp_static_near_Quatd_dependent+0x231>
     10f:      	vmovapd	ymm15, ymmword ptr [rbx - 0x20]
     114:      	vmovapd	ymm14, ymmword ptr [rbx]
     118:      	vmulsd	xmm0, xmm0, xmm4
     11c:      	vmulpd	ymm1, ymm15, ymm14
     121:      	vextractf128	xmm2, ymm1, 0x1
     127:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     12c:      	vaddsd	xmm1, xmm1, xmm3
     130:      	vaddsd	xmm1, xmm1, xmm2
     134:      	vshufpd	xmm2, xmm2, xmm2, 0x1   # xmm2 = xmm2[1,0]
     139:      	vaddsd	xmm1, xmm1, xmm2
     13d:      	vxorpd	xmm2, xmm1, xmm5
     141:      	vucomisd	xmm2, xmm1
     145:      	jbe	0x14b <dex_slerp_static_near_Quatd_dependent+0x14b>
     147:      	vxorpd	ymm15, ymm15, ymm5
     14b:      	vaddsd	xmm8, xmm0, qword ptr [rbx - 0x40]
     150:      	vmaxsd	xmm0, xmm2, xmm1
     154:      	vmaxsd	xmm1, xmm7, xmm0
     158:      	vcmpltsd	xmm0, xmm12, xmm0
     15d:      	vblendvpd	xmm6, xmm1, xmm9, xmm0
     163:      	vucomisd	xmm6, xmm11
     168:      	ja	0xc0 <dex_slerp_static_near_Quatd_dependent+0xc0>
     16e:      	vmovapd	xmm0, xmm6
     172:      	vmovupd	ymmword ptr [rsp + 0x40], ymm15
     178:      	vmovapd	xmm15, xmm11
     17d:      	vmovapd	xmm11, xmm4
     181:      	vmovupd	ymmword ptr [rsp + 0x20], ymm14
     187:      	vzeroupper
     18a:      	call	0x18f <dex_slerp_static_near_Quatd_dependent+0x18f>
		000000000000018b:  IMAGE_REL_AMD64_REL32	acos
     18f:      	vmovapd	xmm12, xmm10
     194:      	vmovapd	xmm10, xmm13
     199:      	vmovapd	xmm13, xmm7
     19d:      	vmovapd	xmm7, xmm0
     1a1:      	vmulsd	xmm8, xmm8, xmm0
     1a5:      	vmovapd	xmm0, xmm8
     1a9:      	call	0x1ae <dex_slerp_static_near_Quatd_dependent+0x1ae>
		00000000000001aa:  IMAGE_REL_AMD64_REL32	sin
     1ae:      	vmovapd	xmm14, xmm9
     1b3:      	vmovapd	xmm9, xmm0
     1b7:      	vmovapd	xmm0, xmm7
     1bb:      	call	0x1c0 <dex_slerp_static_near_Quatd_dependent+0x1c0>
		00000000000001bc:  IMAGE_REL_AMD64_REL32	sin
     1c0:      	vmovapd	xmm7, xmm0
     1c4:      	vmovapd	xmm0, xmm8
     1c8:      	call	0x1cd <dex_slerp_static_near_Quatd_dependent+0x1cd>
		00000000000001c9:  IMAGE_REL_AMD64_REL32	cos
     1cd:      	vbroadcastsd	ymm5, qword ptr [rip] # 0x1d6 <dex_slerp_static_near_Quatd_dependent+0x1d6>
		00000000000001d2:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
     1d6:      	vmovapd	xmm4, xmm11
     1da:      	vmovapd	xmm11, xmm15
     1df:      	vmulsd	xmm1, xmm9, xmm6
     1e3:      	vdivsd	xmm1, xmm1, xmm7
     1e7:      	vsubsd	xmm0, xmm0, xmm1
     1eb:      	vdivsd	xmm1, xmm9, xmm7
     1ef:      	vmovapd	xmm9, xmm14
     1f4:      	vmovapd	xmm7, xmm13
     1f8:      	vmovapd	xmm13, xmm10
     1fd:      	vmovapd	xmm10, xmm12
     202:      	vmovsd	xmm12, qword ptr [rip]  # 0x20a <dex_slerp_static_near_Quatd_dependent+0x20a>
		0000000000000206:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
     20a:      	vbroadcastsd	ymm0, xmm0
     20f:      	vmulpd	ymm0, ymm0, ymmword ptr [rsp + 0x20]
     215:      	vbroadcastsd	ymm1, xmm1
     21a:      	vmulpd	ymm1, ymm1, ymmword ptr [rsp + 0x40]
     220:      	vaddpd	ymm0, ymm1, ymm0
     224:      	jmp	0xd2 <dex_slerp_static_near_Quatd_dependent+0xd2>
     229:      	vmovapd	ymm1, ymmword ptr [rip] # 0x231 <dex_slerp_static_near_Quatd_dependent+0x231>
		000000000000022d:  IMAGE_REL_AMD64_REL32	__ymm@3ff0000000000000000000000000000000000000000000000000000000000000
     231:      	vmovapd	ymmword ptr [rsi], ymm1
     235:      	vmovaps	xmm6, xmmword ptr [rsp + 0x60]
     23b:      	vmovaps	xmm7, xmmword ptr [rsp + 0x70]
     241:      	vmovaps	xmm8, xmmword ptr [rsp + 0x80]
     24a:      	vmovaps	xmm9, xmmword ptr [rsp + 0x90]
     253:      	vmovaps	xmm10, xmmword ptr [rsp + 0xa0]
     25c:      	vmovaps	xmm11, xmmword ptr [rsp + 0xb0]
     265:      	vmovaps	xmm12, xmmword ptr [rsp + 0xc0]
     26e:      	vmovaps	xmm13, xmmword ptr [rsp + 0xd0]
     277:      	vmovaps	xmm14, xmmword ptr [rsp + 0xe0]
     280:      	vmovaps	xmm15, xmmword ptr [rsp + 0xf0]
     289:      	add	rsp, 0x100
     290:      	pop	rbx
     291:      	pop	rdi
     292:      	pop	rsi
     293:      	vzeroupper
     296:      	ret

0000000000000000 <mag_slerp_static_near_Quatd_dependent>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	push	rbx
       3:      	sub	rsp, 0x100
       a:      	vmovapd	xmmword ptr [rsp + 0xf0], xmm13
      13:      	vmovapd	xmmword ptr [rsp + 0xe0], xmm12
      1c:      	vmovapd	xmmword ptr [rsp + 0xd0], xmm11
      25:      	vmovapd	xmmword ptr [rsp + 0xc0], xmm10
      2e:      	vmovapd	xmmword ptr [rsp + 0xb0], xmm9
      37:      	vmovapd	xmmword ptr [rsp + 0xa0], xmm8
      40:      	vmovapd	xmmword ptr [rsp + 0x90], xmm7
      49:      	vmovapd	xmmword ptr [rsp + 0x80], xmm6
      52:      	mov	rsi, rdx
      55:      	test	r8, r8
      58:      	je	0x1aa <mag_slerp_static_near_Quatd_dependent+0x1aa>
      5e:      	mov	rdi, r8
      61:      	mov	rbx, rcx
      64:      	vmovsd	xmm0, qword ptr [rip]   # 0x6c <mag_slerp_static_near_Quatd_dependent+0x6c>
		0000000000000068:  IMAGE_REL_AMD64_REL32	__real@3fd0000000000000
      6c:      	vmovsd	xmm8, qword ptr [rip]   # 0x74 <mag_slerp_static_near_Quatd_dependent+0x74>
		0000000000000070:  IMAGE_REL_AMD64_REL32	__real@3f90000000000000
      74:      	vbroadcastsd	ymm1, qword ptr [rip] # 0x7d <mag_slerp_static_near_Quatd_dependent+0x7d>
		0000000000000079:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      7d:      	vmovupd	ymmword ptr [rsp + 0x40], ymm1
      83:      	vxorpd	xmm9, xmm9, xmm9
      88:      	vmovddup	xmm10, qword ptr [rip]  # xmm10 = mem[0,0]
                                                # 0x90 <mag_slerp_static_near_Quatd_dependent+0x90>
		000000000000008c:  IMAGE_REL_AMD64_REL32	__real@7fffffffffffffff
      90:      	vmovsd	xmm11, qword ptr [rip]  # 0x98 <mag_slerp_static_near_Quatd_dependent+0x98>
		0000000000000094:  IMAGE_REL_AMD64_REL32	__real@3fefffffffffffa6
      98:      	vmovsd	xmm12, qword ptr [rip]  # 0xa0 <mag_slerp_static_near_Quatd_dependent+0xa0>
		000000000000009c:  IMAGE_REL_AMD64_REL32	__real@3ff0000000000000
      a0:      	jmp	0x12f <mag_slerp_static_near_Quatd_dependent+0x12f>
      a5:      	nop	word ptr cs:[rax + rax]
      b0:      	vmovupd	ymmword ptr [rsp + 0x20], ymm4
      b6:      	vmovupd	ymmword ptr [rsp + 0x60], ymm5
      bc:      	vzeroupper
      bf:      	call	0xc4 <mag_slerp_static_near_Quatd_dependent+0xc4>
		00000000000000c0:  IMAGE_REL_AMD64_REL32	acos
      c4:      	vmovapd	xmm6, xmm0
      c8:      	vsubsd	xmm0, xmm12, xmm13
      cd:      	vmulsd	xmm0, xmm0, xmm6
      d1:      	call	0xd6 <mag_slerp_static_near_Quatd_dependent+0xd6>
		00000000000000d2:  IMAGE_REL_AMD64_REL32	sin
      d6:      	vmovapd	xmm7, xmm0
      da:      	vmulsd	xmm0, xmm13, xmm6
      de:      	call	0xe3 <mag_slerp_static_near_Quatd_dependent+0xe3>
		00000000000000df:  IMAGE_REL_AMD64_REL32	sin
      e3:      	vbroadcastsd	ymm1, xmm7
      e8:      	vmulpd	ymm1, ymm1, ymmword ptr [rsp + 0x60]
      ee:      	vbroadcastsd	ymm0, xmm0
      f3:      	vmulpd	ymm0, ymm0, ymmword ptr [rsp + 0x20]
      f9:      	vaddpd	ymm0, ymm1, ymm0
      fd:      	vmovupd	ymmword ptr [rsp + 0x20], ymm0
     103:      	vmovapd	xmm0, xmm6
     107:      	vzeroupper
     10a:      	call	0x10f <mag_slerp_static_near_Quatd_dependent+0x10f>
		000000000000010b:  IMAGE_REL_AMD64_REL32	sin
     10f:      	vbroadcastsd	ymm0, xmm0
     114:      	vmovupd	ymm1, ymmword ptr [rsp + 0x20]
     11a:      	vdivpd	ymm1, ymm1, ymm0
     11e:      	vandpd	xmm0, xmm10, xmm1
     122:      	add	rbx, 0x48
     126:      	dec	rdi
     129:      	je	0x1b2 <mag_slerp_static_near_Quatd_dependent+0x1b2>
     12f:      	vmovupd	ymm4, ymmword ptr [rbx + 0x8]
     134:      	vmovupd	ymm5, ymmword ptr [rbx + 0x28]
     139:      	vmulsd	xmm0, xmm8, xmm0
     13d:      	vmulpd	ymm1, ymm4, ymm5
     141:      	vaddsd	xmm2, xmm9, xmm1
     145:      	vshufpd	xmm3, xmm1, xmm1, 0x1   # xmm3 = xmm1[1,0]
     14a:      	vaddsd	xmm2, xmm2, xmm3
     14e:      	vextractf128	xmm1, ymm1, 0x1
     154:      	vaddsd	xmm2, xmm2, xmm1
     158:      	vshufpd	xmm1, xmm1, xmm1, 0x1   # xmm1 = xmm1[1,0]
     15d:      	vaddsd	xmm1, xmm2, xmm1
     161:      	vucomisd	xmm9, xmm1
     165:      	jbe	0x16d <mag_slerp_static_near_Quatd_dependent+0x16d>
     167:      	vxorpd	ymm5, ymm5, ymmword ptr [rsp + 0x40]
     16d:      	vaddsd	xmm13, xmm0, qword ptr [rbx]
     171:      	vandpd	xmm0, xmm10, xmm1
     175:      	vucomisd	xmm0, xmm11
     17a:      	jb	0xb0 <mag_slerp_static_near_Quatd_dependent+0xb0>
     180:      	vsubsd	xmm0, xmm12, xmm13
     185:      	vbroadcastsd	ymm0, xmm0
     18a:      	vmulpd	ymm0, ymm0, ymm5
     18e:      	vbroadcastsd	ymm1, xmm13
     193:      	vmulpd	ymm1, ymm1, ymm4
     197:      	vaddpd	ymm1, ymm1, ymm0
     19b:      	vandpd	xmm0, xmm10, xmm1
     19f:      	add	rbx, 0x48
     1a3:      	dec	rdi
     1a6:      	jne	0x12f <mag_slerp_static_near_Quatd_dependent+0x12f>
     1a8:      	jmp	0x1b2 <mag_slerp_static_near_Quatd_dependent+0x1b2>
     1aa:      	vmovapd	ymm1, ymmword ptr [rip] # 0x1b2 <mag_slerp_static_near_Quatd_dependent+0x1b2>
		00000000000001ae:  IMAGE_REL_AMD64_REL32	__ymm@3ff0000000000000000000000000000000000000000000000000000000000000
     1b2:      	vmovupd	ymmword ptr [rsi], ymm1
     1b6:      	vmovaps	xmm6, xmmword ptr [rsp + 0x80]
     1bf:      	vmovaps	xmm7, xmmword ptr [rsp + 0x90]
     1c8:      	vmovaps	xmm8, xmmword ptr [rsp + 0xa0]
     1d1:      	vmovaps	xmm9, xmmword ptr [rsp + 0xb0]
     1da:      	vmovaps	xmm10, xmmword ptr [rsp + 0xc0]
     1e3:      	vmovaps	xmm11, xmmword ptr [rsp + 0xd0]
     1ec:      	vmovaps	xmm12, xmmword ptr [rsp + 0xe0]
     1f5:      	vmovaps	xmm13, xmmword ptr [rsp + 0xf0]
     1fe:      	add	rsp, 0x100
     205:      	pop	rbx
     206:      	pop	rdi
     207:      	pop	rsi
     208:      	vzeroupper
     20b:      	ret

0000000000000000 <dex_axis_angle_Quatf16_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	r13
       6:      	push	r12
       8:      	push	rsi
       9:      	push	rdi
       a:      	push	rbp
       b:      	push	rbx
       c:      	sub	rsp, 0x178
      13:      	vmovaps	xmmword ptr [rsp + 0x160], xmm7
      1c:      	vmovaps	xmmword ptr [rsp + 0x150], xmm6
      25:      	mov	qword ptr [rsp + 0xa0], rcx
      2d:      	mov	qword ptr [rsp + 0xa8], r8
      35:      	test	r8, r8
      38:      	je	0x49e <dex_axis_angle_Quatf16_independent+0x49e>
      3e:      	mov	rdi, rdx
      41:      	xor	r14d, r14d
      44:      	vmovss	xmm7, dword ptr [rip]   # 0x4c <dex_axis_angle_Quatf16_independent+0x4c>
		0000000000000048:  IMAGE_REL_AMD64_REL32	__real@3f000000
      4c:      	mov	r15, qword ptr [rip]    # 0x53 <dex_axis_angle_Quatf16_independent+0x53>
		000000000000004f:  IMAGE_REL_AMD64_REL32	__imp_sinf
      53:      	mov	r12, qword ptr [rip]    # 0x5a <dex_axis_angle_Quatf16_independent+0x5a>
		0000000000000056:  IMAGE_REL_AMD64_REL32	__imp_cosf
      5a:      	lea	r13, [rip + 0x1c]       # 0x7d <dex_axis_angle_Quatf16_independent+0x7d>
		000000000000005d:  IMAGE_REL_AMD64_REL32	.rdata
      61:      	lea	rbp, [rip]              # 0x68 <dex_axis_angle_Quatf16_independent+0x68>
		0000000000000064:  IMAGE_REL_AMD64_REL32	.rdata
      68:      	jmp	0x108 <dex_axis_angle_Quatf16_independent+0x108>
      6d:      	nop	dword ptr [rax]
      70:      	vmovups	ymm4, ymmword ptr [rsp + 0x40]
      76:      	vmulps	ymm0, ymm4, ymmword ptr [rsi + 0xe0]
      7e:      	vmovups	ymm5, ymmword ptr [rsp + 0x20]
      84:      	vmulps	ymm1, ymm5, ymmword ptr [rsi + 0xc0]
      8c:      	vmulps	ymm2, ymm4, ymmword ptr [rsi + 0xa0]
      94:      	vmulps	ymm3, ymm5, ymmword ptr [rsi + 0x80]
      9c:      	vmulps	ymm4, ymm4, ymmword ptr [rsi + 0x60]
      a1:      	vmulps	ymm5, ymm5, ymmword ptr [rsi + 0x40]
      a6:      	mov	rax, r14
      a9:      	shl	rax, 0x8
      ad:      	vmovaps	ymmword ptr [rdi + rax], ymm5
      b2:      	vmovaps	ymmword ptr [rdi + rax + 0x20], ymm4
      b8:      	vmovaps	ymmword ptr [rdi + rax + 0x40], ymm3
      be:      	vmovaps	ymmword ptr [rdi + rax + 0x60], ymm2
      c4:      	vmovaps	ymmword ptr [rdi + rax + 0x80], ymm1
      cd:      	vmovaps	ymmword ptr [rdi + rax + 0xa0], ymm0
      d6:      	vmovups	ymm0, ymmword ptr [rsp + 0x60]
      dc:      	vmovaps	ymmword ptr [rdi + rax + 0xc0], ymm0
      e5:      	vmovups	ymm0, ymmword ptr [rsp + 0x80]
      ee:      	vmovaps	ymmword ptr [rdi + rax + 0xe0], ymm0
      f7:      	inc	r14
      fa:      	cmp	r14, qword ptr [rsp + 0xa8]
     102:      	je	0x49e <dex_axis_angle_Quatf16_independent+0x49e>
     108:      	lea	rax, [r14 + 4*r14]
     10c:      	shl	rax, 0x6
     110:      	mov	rcx, qword ptr [rsp + 0xa0]
     118:      	lea	rsi, [rcx + rax]
     11c:      	vmovaps	ymm0, ymmword ptr [rcx + rax]
     121:      	vmovups	ymmword ptr [rsp + 0xd0], ymm0
     12a:      	vmovaps	ymm0, ymmword ptr [rcx + rax + 0x20]
     130:      	vmovups	ymmword ptr [rsp + 0xb0], ymm0
     139:      	xor	ebx, ebx
     13b:      	jmp	0x186 <dex_axis_angle_Quatf16_independent+0x186>
     13d:      	vmovups	ymm2, ymmword ptr [rsp + 0x40]
     143:      	vblendps	ymm2, ymm2, ymm1, 0x10  # ymm2 = ymm2[0,1,2,3],ymm1[4],ymm2[5,6,7]
     149:      	vmovups	ymmword ptr [rsp + 0x40], ymm2
     14f:      	vbroadcastss	ymm0, xmm0
     154:      	vmovups	ymm1, ymmword ptr [rsp + 0x80]
     15d:      	vblendps	ymm1, ymm1, ymm0, 0x10  # ymm1 = ymm1[0,1,2,3],ymm0[4],ymm1[5,6,7]
     163:      	nop	word ptr cs:[rax + rax]
     170:      	vmovups	ymmword ptr [rsp + 0x80], ymm1
     179:      	inc	rbx
     17c:      	cmp	rbx, 0x10
     180:      	je	0x70 <dex_axis_angle_Quatf16_independent+0x70>
     186:      	vmovups	ymm0, ymmword ptr [rsp + 0xd0]
     18f:      	vmovups	ymmword ptr [rsp + 0x110], ymm0
     198:      	vmovups	ymm0, ymmword ptr [rsp + 0xb0]
     1a1:      	vmovups	ymmword ptr [rsp + 0x130], ymm0
     1aa:      	vmulss	xmm6, xmm7, dword ptr [rsp + 4*rbx + 0x110]
     1b3:      	vmovaps	xmm0, xmm6
     1b7:      	vzeroupper
     1ba:      	call	r15
     1bd:      	vmovups	ymmword ptr [rsp + 0xf0], ymm0
     1c6:      	vmovaps	xmm0, xmm6
     1ca:      	vzeroupper
     1cd:      	call	r12
     1d0:      	vmovups	ymm2, ymmword ptr [rsp + 0xf0]
     1d9:      	vbroadcastss	ymm1, xmm2
     1de:      	cmp	rbx, 0x7
     1e2:      	ja	0x230 <dex_axis_angle_Quatf16_independent+0x230>
     1e4:      	cmp	ebx, 0x6
     1e7:      	ja	0x338 <dex_axis_angle_Quatf16_independent+0x338>
     1ed:      	mov	eax, ebx
     1ef:      	movsxd	rax, dword ptr [r13 + 4*rax]
     1f4:      	add	rax, r13
     1f7:      	jmp	rax
     1f9:      	vmovups	ymm1, ymmword ptr [rsp + 0x20]
     1ff:      	vblendps	ymm1, ymm1, ymm2, 0x1   # ymm1 = ymm2[0],ymm1[1,2,3,4,5,6,7]
     205:      	vmovups	ymmword ptr [rsp + 0x20], ymm1
     20b:      	vmovups	ymm1, ymmword ptr [rsp + 0x60]
     211:      	vblendps	ymm1, ymm1, ymm0, 0x1   # ymm1 = ymm0[0],ymm1[1,2,3,4,5,6,7]
     217:      	vmovups	ymmword ptr [rsp + 0x60], ymm1
     21d:      	jmp	0x179 <dex_axis_angle_Quatf16_independent+0x179>
     222:      	nop	word ptr cs:[rax + rax]
     230:      	lea	eax, [rbx - 0x8]
     233:      	cmp	eax, 0x6
     236:      	ja	0x366 <dex_axis_angle_Quatf16_independent+0x366>
     23c:      	movsxd	rax, dword ptr [rbp + 4*rax]
     241:      	add	rax, rbp
     244:      	jmp	rax
     246:      	vmovups	ymm1, ymmword ptr [rsp + 0x40]
     24c:      	vblendps	ymm1, ymm1, ymm2, 0x1   # ymm1 = ymm2[0],ymm1[1,2,3,4,5,6,7]
     252:      	vmovups	ymmword ptr [rsp + 0x40], ymm1
     258:      	vmovups	ymm1, ymmword ptr [rsp + 0x80]
     261:      	vblendps	ymm1, ymm1, ymm0, 0x1   # ymm1 = ymm0[0],ymm1[1,2,3,4,5,6,7]
     267:      	jmp	0x170 <dex_axis_angle_Quatf16_independent+0x170>
     26c:      	vmovups	ymm2, ymmword ptr [rsp + 0x20]
     272:      	vblendps	ymm2, ymm2, ymm1, 0x10  # ymm2 = ymm2[0,1,2,3],ymm1[4],ymm2[5,6,7]
     278:      	vmovups	ymmword ptr [rsp + 0x20], ymm2
     27e:      	vbroadcastss	ymm0, xmm0
     283:      	vmovups	ymm1, ymmword ptr [rsp + 0x60]
     289:      	vblendps	ymm1, ymm1, ymm0, 0x10  # ymm1 = ymm1[0,1,2,3],ymm0[4],ymm1[5,6,7]
     28f:      	vmovups	ymmword ptr [rsp + 0x60], ymm1
     295:      	jmp	0x179 <dex_axis_angle_Quatf16_independent+0x179>
     29a:      	vmovups	ymm2, ymmword ptr [rsp + 0x20]
     2a0:      	vblendps	ymm2, ymm2, ymm1, 0x4   # ymm2 = ymm2[0,1],ymm1[2],ymm2[3,4,5,6,7]
     2a6:      	vmovups	ymmword ptr [rsp + 0x20], ymm2
     2ac:      	vmovups	ymm1, ymmword ptr [rsp + 0x60]
     2b2:      	vinsertps	xmm0, xmm1, xmm0, 0x20 # xmm0 = xmm1[0,1],xmm0[0],xmm1[3]
     2b8:      	jmp	0x3af <dex_axis_angle_Quatf16_independent+0x3af>
     2bd:      	vmovups	ymm2, ymmword ptr [rsp + 0x40]
     2c3:      	vblendps	ymm2, ymm2, ymm1, 0x4   # ymm2 = ymm2[0,1],ymm1[2],ymm2[3,4,5,6,7]
     2c9:      	vmovups	ymmword ptr [rsp + 0x40], ymm2
     2cf:      	vmovups	ymm1, ymmword ptr [rsp + 0x80]
     2d8:      	vinsertps	xmm0, xmm1, xmm0, 0x20 # xmm0 = xmm1[0,1],xmm0[0],xmm1[3]
     2de:      	vblendps	ymm1, ymm1, ymm0, 0xf   # ymm1 = ymm0[0,1,2,3],ymm1[4,5,6,7]
     2e4:      	jmp	0x170 <dex_axis_angle_Quatf16_independent+0x170>
     2e9:      	vmovups	ymm2, ymmword ptr [rsp + 0x20]
     2ef:      	vblendps	ymm2, ymm2, ymm1, 0x8   # ymm2 = ymm2[0,1,2],ymm1[3],ymm2[4,5,6,7]
     2f5:      	vmovups	ymmword ptr [rsp + 0x20], ymm2
     2fb:      	vmovups	ymm1, ymmword ptr [rsp + 0x60]
     301:      	vinsertps	xmm0, xmm1, xmm0, 0x30 # xmm0 = xmm1[0,1,2],xmm0[0]
     307:      	jmp	0x3af <dex_axis_angle_Quatf16_independent+0x3af>
     30c:      	vmovups	ymm2, ymmword ptr [rsp + 0x40]
     312:      	vblendps	ymm2, ymm2, ymm1, 0x8   # ymm2 = ymm2[0,1,2],ymm1[3],ymm2[4,5,6,7]
     318:      	vmovups	ymmword ptr [rsp + 0x40], ymm2
     31e:      	vmovups	ymm1, ymmword ptr [rsp + 0x80]
     327:      	vinsertps	xmm0, xmm1, xmm0, 0x30 # xmm0 = xmm1[0,1,2],xmm0[0]
     32d:      	vblendps	ymm1, ymm1, ymm0, 0xf   # ymm1 = ymm0[0,1,2,3],ymm1[4,5,6,7]
     333:      	jmp	0x170 <dex_axis_angle_Quatf16_independent+0x170>
     338:      	vmovups	ymm2, ymmword ptr [rsp + 0x20]
     33e:      	vblendps	ymm2, ymm2, ymm1, 0x80  # ymm2 = ymm2[0,1,2,3,4,5,6],ymm1[7]
     344:      	vmovups	ymmword ptr [rsp + 0x20], ymm2
     34a:      	vbroadcastss	ymm0, xmm0
     34f:      	vmovups	ymm1, ymmword ptr [rsp + 0x60]
     355:      	vblendps	ymm1, ymm1, ymm0, 0x80  # ymm1 = ymm1[0,1,2,3,4,5,6],ymm0[7]
     35b:      	vmovups	ymmword ptr [rsp + 0x60], ymm1
     361:      	jmp	0x179 <dex_axis_angle_Quatf16_independent+0x179>
     366:      	vmovups	ymm2, ymmword ptr [rsp + 0x40]
     36c:      	vblendps	ymm2, ymm2, ymm1, 0x80  # ymm2 = ymm2[0,1,2,3,4,5,6],ymm1[7]
     372:      	vmovups	ymmword ptr [rsp + 0x40], ymm2
     378:      	vbroadcastss	ymm0, xmm0
     37d:      	vmovups	ymm1, ymmword ptr [rsp + 0x80]
     386:      	vblendps	ymm1, ymm1, ymm0, 0x80  # ymm1 = ymm1[0,1,2,3,4,5,6],ymm0[7]
     38c:      	jmp	0x170 <dex_axis_angle_Quatf16_independent+0x170>
     391:      	vmovups	ymm2, ymmword ptr [rsp + 0x20]
     397:      	vblendps	ymm2, ymm2, ymm1, 0x2   # ymm2 = ymm2[0],ymm1[1],ymm2[2,3,4,5,6,7]
     39d:      	vmovups	ymmword ptr [rsp + 0x20], ymm2
     3a3:      	vmovups	ymm1, ymmword ptr [rsp + 0x60]
     3a9:      	vinsertps	xmm0, xmm1, xmm0, 0x10 # xmm0 = xmm1[0],xmm0[0],xmm1[2,3]
     3af:      	vblendps	ymm1, ymm1, ymm0, 0xf   # ymm1 = ymm0[0,1,2,3],ymm1[4,5,6,7]
     3b5:      	vmovups	ymmword ptr [rsp + 0x60], ymm1
     3bb:      	jmp	0x179 <dex_axis_angle_Quatf16_independent+0x179>
     3c0:      	vmovups	ymm2, ymmword ptr [rsp + 0x40]
     3c6:      	vblendps	ymm2, ymm2, ymm1, 0x2   # ymm2 = ymm2[0],ymm1[1],ymm2[2,3,4,5,6,7]
     3cc:      	vmovups	ymmword ptr [rsp + 0x40], ymm2
     3d2:      	vmovups	ymm1, ymmword ptr [rsp + 0x80]
     3db:      	vinsertps	xmm0, xmm1, xmm0, 0x10 # xmm0 = xmm1[0],xmm0[0],xmm1[2,3]
     3e1:      	vblendps	ymm1, ymm1, ymm0, 0xf   # ymm1 = ymm0[0,1,2,3],ymm1[4,5,6,7]
     3e7:      	jmp	0x170 <dex_axis_angle_Quatf16_independent+0x170>
     3ec:      	vmovups	ymm2, ymmword ptr [rsp + 0x20]
     3f2:      	vblendps	ymm2, ymm2, ymm1, 0x20  # ymm2 = ymm2[0,1,2,3,4],ymm1[5],ymm2[6,7]
     3f8:      	vmovups	ymmword ptr [rsp + 0x20], ymm2
     3fe:      	vbroadcastss	ymm0, xmm0
     403:      	vmovups	ymm1, ymmword ptr [rsp + 0x60]
     409:      	vblendps	ymm1, ymm1, ymm0, 0x20  # ymm1 = ymm1[0,1,2,3,4],ymm0[5],ymm1[6,7]
     40f:      	vmovups	ymmword ptr [rsp + 0x60], ymm1
     415:      	jmp	0x179 <dex_axis_angle_Quatf16_independent+0x179>
     41a:      	vmovups	ymm2, ymmword ptr [rsp + 0x40]
     420:      	vblendps	ymm2, ymm2, ymm1, 0x20  # ymm2 = ymm2[0,1,2,3,4],ymm1[5],ymm2[6,7]
     426:      	vmovups	ymmword ptr [rsp + 0x40], ymm2
     42c:      	vbroadcastss	ymm0, xmm0
     431:      	vmovups	ymm1, ymmword ptr [rsp + 0x80]
     43a:      	vblendps	ymm1, ymm1, ymm0, 0x20  # ymm1 = ymm1[0,1,2,3,4],ymm0[5],ymm1[6,7]
     440:      	jmp	0x170 <dex_axis_angle_Quatf16_independent+0x170>
     445:      	vmovups	ymm2, ymmword ptr [rsp + 0x20]
     44b:      	vblendps	ymm2, ymm2, ymm1, 0x40  # ymm2 = ymm2[0,1,2,3,4,5],ymm1[6],ymm2[7]
     451:      	vmovups	ymmword ptr [rsp + 0x20], ymm2
     457:      	vbroadcastss	ymm0, xmm0
     45c:      	vmovups	ymm1, ymmword ptr [rsp + 0x60]
     462:      	vblendps	ymm1, ymm1, ymm0, 0x40  # ymm1 = ymm1[0,1,2,3,4,5],ymm0[6],ymm1[7]
     468:      	vmovups	ymmword ptr [rsp + 0x60], ymm1
     46e:      	jmp	0x179 <dex_axis_angle_Quatf16_independent+0x179>
     473:      	vmovups	ymm2, ymmword ptr [rsp + 0x40]
     479:      	vblendps	ymm2, ymm2, ymm1, 0x40  # ymm2 = ymm2[0,1,2,3,4,5],ymm1[6],ymm2[7]
     47f:      	vmovups	ymmword ptr [rsp + 0x40], ymm2
     485:      	vbroadcastss	ymm0, xmm0
     48a:      	vmovups	ymm1, ymmword ptr [rsp + 0x80]
     493:      	vblendps	ymm1, ymm1, ymm0, 0x40  # ymm1 = ymm1[0,1,2,3,4,5],ymm0[6],ymm1[7]
     499:      	jmp	0x170 <dex_axis_angle_Quatf16_independent+0x170>
     49e:      	vmovaps	xmm6, xmmword ptr [rsp + 0x150]
     4a7:      	vmovaps	xmm7, xmmword ptr [rsp + 0x160]
     4b0:      	add	rsp, 0x178
     4b7:      	pop	rbx
     4b8:      	pop	rbp
     4b9:      	pop	rdi
     4ba:      	pop	rsi
     4bb:      	pop	r12
     4bd:      	pop	r13
     4bf:      	pop	r14
     4c1:      	pop	r15
     4c3:      	vzeroupper
     4c6:      	ret

0000000000000000 <mag_axis_angle_Quatf16_independent>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x60
       b:      	vmovaps	xmmword ptr [rsp + 0x50], xmm9
      11:      	vmovaps	xmmword ptr [rsp + 0x40], xmm8
      17:      	vmovaps	xmmword ptr [rsp + 0x30], xmm7
      1d:      	vmovaps	xmmword ptr [rsp + 0x20], xmm6
      23:      	test	r8, r8
      26:      	je	0x492 <mag_axis_angle_Quatf16_independent+0x492>
      2c:      	mov	rsi, r8
      2f:      	mov	rdi, rdx
      32:      	mov	rbx, rcx
      35:      	add	rdi, 0xfc
      3c:      	vmovss	xmm7, dword ptr [rip]   # 0x44 <mag_axis_angle_Quatf16_independent+0x44>
		0000000000000040:  IMAGE_REL_AMD64_REL32	__real@3f000000
      44:      	mov	r14, qword ptr [rip]    # 0x4b <mag_axis_angle_Quatf16_independent+0x4b>
		0000000000000047:  IMAGE_REL_AMD64_REL32	__imp_sinf
      4b:      	mov	r15, qword ptr [rip]    # 0x52 <mag_axis_angle_Quatf16_independent+0x52>
		000000000000004e:  IMAGE_REL_AMD64_REL32	__imp_cosf
      52:      	nop	word ptr cs:[rax + rax]
      60:      	vmovss	xmm8, dword ptr [rbx + 0x48]
      65:      	vmulss	xmm6, xmm7, dword ptr [rbx]
      69:      	vmovsd	xmm9, qword ptr [rbx + 0x40]
      6e:      	vmovaps	xmm0, xmm6
      72:      	call	r14
      75:      	vbroadcastss	xmm1, xmm0
      7a:      	vmulps	xmm9, xmm9, xmm1
      7e:      	vmulss	xmm8, xmm8, xmm0
      82:      	vmovaps	xmm0, xmm6
      86:      	call	r15
      89:      	vmovlps	qword ptr [rdi - 0xfc], xmm9
      91:      	vmovss	dword ptr [rdi - 0xf4], xmm8
      99:      	vmovss	dword ptr [rdi - 0xf0], xmm0
      a1:      	vmovss	xmm8, dword ptr [rbx + 0x58]
      a6:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x4]
      ab:      	vmovsd	xmm9, qword ptr [rbx + 0x50]
      b0:      	vmovaps	xmm0, xmm6
      b4:      	call	r14
      b7:      	vbroadcastss	xmm1, xmm0
      bc:      	vmulps	xmm9, xmm9, xmm1
      c0:      	vmulss	xmm8, xmm8, xmm0
      c4:      	vmovaps	xmm0, xmm6
      c8:      	call	r15
      cb:      	vmovlps	qword ptr [rdi - 0xec], xmm9
      d3:      	vmovss	dword ptr [rdi - 0xe4], xmm8
      db:      	vmovss	dword ptr [rdi - 0xe0], xmm0
      e3:      	vmovss	xmm8, dword ptr [rbx + 0x68]
      e8:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x8]
      ed:      	vmovsd	xmm9, qword ptr [rbx + 0x60]
      f2:      	vmovaps	xmm0, xmm6
      f6:      	call	r14
      f9:      	vbroadcastss	xmm1, xmm0
      fe:      	vmulps	xmm9, xmm9, xmm1
     102:      	vmulss	xmm8, xmm8, xmm0
     106:      	vmovaps	xmm0, xmm6
     10a:      	call	r15
     10d:      	vmovlps	qword ptr [rdi - 0xdc], xmm9
     115:      	vmovss	dword ptr [rdi - 0xd4], xmm8
     11d:      	vmovss	dword ptr [rdi - 0xd0], xmm0
     125:      	vmovss	xmm8, dword ptr [rbx + 0x78]
     12a:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0xc]
     12f:      	vmovsd	xmm9, qword ptr [rbx + 0x70]
     134:      	vmovaps	xmm0, xmm6
     138:      	call	r14
     13b:      	vbroadcastss	xmm1, xmm0
     140:      	vmulps	xmm9, xmm9, xmm1
     144:      	vmulss	xmm8, xmm8, xmm0
     148:      	vmovaps	xmm0, xmm6
     14c:      	call	r15
     14f:      	vmovlps	qword ptr [rdi - 0xcc], xmm9
     157:      	vmovss	dword ptr [rdi - 0xc4], xmm8
     15f:      	vmovss	dword ptr [rdi - 0xc0], xmm0
     167:      	vmovss	xmm8, dword ptr [rbx + 0x88]
     16f:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x10]
     174:      	vmovsd	xmm9, qword ptr [rbx + 0x80]
     17c:      	vmovaps	xmm0, xmm6
     180:      	call	r14
     183:      	vbroadcastss	xmm1, xmm0
     188:      	vmulps	xmm9, xmm9, xmm1
     18c:      	vmulss	xmm8, xmm8, xmm0
     190:      	vmovaps	xmm0, xmm6
     194:      	call	r15
     197:      	vmovlps	qword ptr [rdi - 0xbc], xmm9
     19f:      	vmovss	dword ptr [rdi - 0xb4], xmm8
     1a7:      	vmovss	dword ptr [rdi - 0xb0], xmm0
     1af:      	vmovss	xmm8, dword ptr [rbx + 0x98]
     1b7:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x14]
     1bc:      	vmovsd	xmm9, qword ptr [rbx + 0x90]
     1c4:      	vmovaps	xmm0, xmm6
     1c8:      	call	r14
     1cb:      	vbroadcastss	xmm1, xmm0
     1d0:      	vmulps	xmm9, xmm9, xmm1
     1d4:      	vmulss	xmm8, xmm8, xmm0
     1d8:      	vmovaps	xmm0, xmm6
     1dc:      	call	r15
     1df:      	vmovlps	qword ptr [rdi - 0xac], xmm9
     1e7:      	vmovss	dword ptr [rdi - 0xa4], xmm8
     1ef:      	vmovss	dword ptr [rdi - 0xa0], xmm0
     1f7:      	vmovss	xmm8, dword ptr [rbx + 0xa8]
     1ff:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x18]
     204:      	vmovsd	xmm9, qword ptr [rbx + 0xa0]
     20c:      	vmovaps	xmm0, xmm6
     210:      	call	r14
     213:      	vbroadcastss	xmm1, xmm0
     218:      	vmulps	xmm9, xmm9, xmm1
     21c:      	vmulss	xmm8, xmm8, xmm0
     220:      	vmovaps	xmm0, xmm6
     224:      	call	r15
     227:      	vmovlps	qword ptr [rdi - 0x9c], xmm9
     22f:      	vmovss	dword ptr [rdi - 0x94], xmm8
     237:      	vmovss	dword ptr [rdi - 0x90], xmm0
     23f:      	vmovss	xmm8, dword ptr [rbx + 0xb8]
     247:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x1c]
     24c:      	vmovsd	xmm9, qword ptr [rbx + 0xb0]
     254:      	vmovaps	xmm0, xmm6
     258:      	call	r14
     25b:      	vbroadcastss	xmm1, xmm0
     260:      	vmulps	xmm9, xmm9, xmm1
     264:      	vmulss	xmm8, xmm8, xmm0
     268:      	vmovaps	xmm0, xmm6
     26c:      	call	r15
     26f:      	vmovlps	qword ptr [rdi - 0x8c], xmm9
     277:      	vmovss	dword ptr [rdi - 0x84], xmm8
     27f:      	vmovss	dword ptr [rdi - 0x80], xmm0
     284:      	vmovss	xmm8, dword ptr [rbx + 0xc8]
     28c:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x20]
     291:      	vmovsd	xmm9, qword ptr [rbx + 0xc0]
     299:      	vmovaps	xmm0, xmm6
     29d:      	call	r14
     2a0:      	vbroadcastss	xmm1, xmm0
     2a5:      	vmulps	xmm9, xmm9, xmm1
     2a9:      	vmulss	xmm8, xmm8, xmm0
     2ad:      	vmovaps	xmm0, xmm6
     2b1:      	call	r15
     2b4:      	vmovlps	qword ptr [rdi - 0x7c], xmm9
     2b9:      	vmovss	dword ptr [rdi - 0x74], xmm8
     2be:      	vmovss	dword ptr [rdi - 0x70], xmm0
     2c3:      	vmovss	xmm8, dword ptr [rbx + 0xd8]
     2cb:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x24]
     2d0:      	vmovsd	xmm9, qword ptr [rbx + 0xd0]
     2d8:      	vmovaps	xmm0, xmm6
     2dc:      	call	r14
     2df:      	vbroadcastss	xmm1, xmm0
     2e4:      	vmulps	xmm9, xmm9, xmm1
     2e8:      	vmulss	xmm8, xmm8, xmm0
     2ec:      	vmovaps	xmm0, xmm6
     2f0:      	call	r15
     2f3:      	vmovlps	qword ptr [rdi - 0x6c], xmm9
     2f8:      	vmovss	dword ptr [rdi - 0x64], xmm8
     2fd:      	vmovss	dword ptr [rdi - 0x60], xmm0
     302:      	vmovss	xmm8, dword ptr [rbx + 0xe8]
     30a:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x28]
     30f:      	vmovsd	xmm9, qword ptr [rbx + 0xe0]
     317:      	vmovaps	xmm0, xmm6
     31b:      	call	r14
     31e:      	vbroadcastss	xmm1, xmm0
     323:      	vmulps	xmm9, xmm9, xmm1
     327:      	vmulss	xmm8, xmm8, xmm0
     32b:      	vmovaps	xmm0, xmm6
     32f:      	call	r15
     332:      	vmovlps	qword ptr [rdi - 0x5c], xmm9
     337:      	vmovss	dword ptr [rdi - 0x54], xmm8
     33c:      	vmovss	dword ptr [rdi - 0x50], xmm0
     341:      	vmovss	xmm8, dword ptr [rbx + 0xf8]
     349:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x2c]
     34e:      	vmovsd	xmm9, qword ptr [rbx + 0xf0]
     356:      	vmovaps	xmm0, xmm6
     35a:      	call	r14
     35d:      	vbroadcastss	xmm1, xmm0
     362:      	vmulps	xmm9, xmm9, xmm1
     366:      	vmulss	xmm8, xmm8, xmm0
     36a:      	vmovaps	xmm0, xmm6
     36e:      	call	r15
     371:      	vmovlps	qword ptr [rdi - 0x4c], xmm9
     376:      	vmovss	dword ptr [rdi - 0x44], xmm8
     37b:      	vmovss	dword ptr [rdi - 0x40], xmm0
     380:      	vmovss	xmm8, dword ptr [rbx + 0x108]
     388:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x30]
     38d:      	vmovsd	xmm9, qword ptr [rbx + 0x100]
     395:      	vmovaps	xmm0, xmm6
     399:      	call	r14
     39c:      	vbroadcastss	xmm1, xmm0
     3a1:      	vmulps	xmm9, xmm9, xmm1
     3a5:      	vmulss	xmm8, xmm8, xmm0
     3a9:      	vmovaps	xmm0, xmm6
     3ad:      	call	r15
     3b0:      	vmovlps	qword ptr [rdi - 0x3c], xmm9
     3b5:      	vmovss	dword ptr [rdi - 0x34], xmm8
     3ba:      	vmovss	dword ptr [rdi - 0x30], xmm0
     3bf:      	vmovss	xmm8, dword ptr [rbx + 0x118]
     3c7:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x34]
     3cc:      	vmovsd	xmm9, qword ptr [rbx + 0x110]
     3d4:      	vmovaps	xmm0, xmm6
     3d8:      	call	r14
     3db:      	vbroadcastss	xmm1, xmm0
     3e0:      	vmulps	xmm9, xmm9, xmm1
     3e4:      	vmulss	xmm8, xmm8, xmm0
     3e8:      	vmovaps	xmm0, xmm6
     3ec:      	call	r15
     3ef:      	vmovlps	qword ptr [rdi - 0x2c], xmm9
     3f4:      	vmovss	dword ptr [rdi - 0x24], xmm8
     3f9:      	vmovss	dword ptr [rdi - 0x20], xmm0
     3fe:      	vmovss	xmm8, dword ptr [rbx + 0x128]
     406:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x38]
     40b:      	vmovsd	xmm9, qword ptr [rbx + 0x120]
     413:      	vmovaps	xmm0, xmm6
     417:      	call	r14
     41a:      	vbroadcastss	xmm1, xmm0
     41f:      	vmulps	xmm9, xmm9, xmm1
     423:      	vmulss	xmm8, xmm8, xmm0
     427:      	vmovaps	xmm0, xmm6
     42b:      	call	r15
     42e:      	vmovlps	qword ptr [rdi - 0x1c], xmm9
     433:      	vmovss	dword ptr [rdi - 0x14], xmm8
     438:      	vmovss	dword ptr [rdi - 0x10], xmm0
     43d:      	vmovss	xmm8, dword ptr [rbx + 0x138]
     445:      	vmulss	xmm6, xmm7, dword ptr [rbx + 0x3c]
     44a:      	vmovsd	xmm9, qword ptr [rbx + 0x130]
     452:      	vmovaps	xmm0, xmm6
     456:      	call	r14
     459:      	vbroadcastss	xmm1, xmm0
     45e:      	vmulps	xmm9, xmm9, xmm1
     462:      	vmulss	xmm8, xmm8, xmm0
     466:      	vmovaps	xmm0, xmm6
     46a:      	call	r15
     46d:      	vmovlps	qword ptr [rdi - 0xc], xmm9
     472:      	vmovss	dword ptr [rdi - 0x4], xmm8
     477:      	vmovss	dword ptr [rdi], xmm0
     47b:      	add	rbx, 0x140
     482:      	add	rdi, 0x100
     489:      	dec	rsi
     48c:      	jne	0x60 <mag_axis_angle_Quatf16_independent+0x60>
     492:      	vmovaps	xmm6, xmmword ptr [rsp + 0x20]
     498:      	vmovaps	xmm7, xmmword ptr [rsp + 0x30]
     49e:      	vmovaps	xmm8, xmmword ptr [rsp + 0x40]
     4a4:      	vmovaps	xmm9, xmmword ptr [rsp + 0x50]
     4aa:      	add	rsp, 0x60
     4ae:      	pop	rbx
     4af:      	pop	rdi
     4b0:      	pop	rsi
     4b1:      	pop	r14
     4b3:      	pop	r15
     4b5:      	ret

0000000000000000 <dex_inverse_Quatd2_independent>:
       0:      	sub	rsp, 0x28
       4:      	vmovapd	xmmword ptr [rsp + 0x10], xmm7
       a:      	vmovapd	xmmword ptr [rsp], xmm6
       f:      	test	r8, r8
      12:      	je	0x9f <dex_inverse_Quatd2_independent+0x9f>
      18:      	mov	eax, 0x30
      1d:      	vmovddup	xmm0, qword ptr [rip]   # xmm0 = mem[0,0]
                                                # 0x25 <dex_inverse_Quatd2_independent+0x25>
		0000000000000021:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      25:      	nop	word ptr cs:[rax + rax]
      30:      	vmovapd	xmm1, xmmword ptr [rcx + rax - 0x30]
      36:      	vmovapd	xmm2, xmmword ptr [rcx + rax - 0x20]
      3c:      	vmovapd	xmm3, xmmword ptr [rcx + rax - 0x10]
      42:      	vmovapd	xmm4, xmmword ptr [rcx + rax]
      47:      	vxorpd	xmm5, xmm3, xmm0
      4b:      	vxorpd	xmm6, xmm2, xmm0
      4f:      	vxorpd	xmm7, xmm1, xmm0
      53:      	vmulpd	xmm1, xmm1, xmm1
      57:      	vmulpd	xmm2, xmm2, xmm2
      5b:      	vaddpd	xmm1, xmm2, xmm1
      5f:      	vmulpd	xmm2, xmm3, xmm3
      63:      	vaddpd	xmm1, xmm2, xmm1
      67:      	vmulpd	xmm2, xmm4, xmm4
      6b:      	vaddpd	xmm1, xmm2, xmm1
      6f:      	vdivpd	xmm2, xmm7, xmm1
      73:      	vdivpd	xmm3, xmm6, xmm1
      77:      	vdivpd	xmm5, xmm5, xmm1
      7b:      	vdivpd	xmm1, xmm4, xmm1
      7f:      	vmovapd	xmmword ptr [rdx + rax - 0x30], xmm2
      85:      	vmovapd	xmmword ptr [rdx + rax - 0x20], xmm3
      8b:      	vmovapd	xmmword ptr [rdx + rax - 0x10], xmm5
      91:      	vmovapd	xmmword ptr [rdx + rax], xmm1
      96:      	add	rax, 0x40
      9a:      	dec	r8
      9d:      	jne	0x30 <dex_inverse_Quatd2_independent+0x30>
      9f:      	vmovaps	xmm6, xmmword ptr [rsp]
      a4:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
      aa:      	add	rsp, 0x28
      ae:      	ret

0000000000000000 <mag_inverse_Quatd2_independent>:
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
      4b:      	je	0x147 <mag_inverse_Quatd2_independent+0x147>
      51:      	cmp	r8, 0x4
      55:      	jb	0x7b <mag_inverse_Quatd2_independent+0x7b>
      57:      	mov	rax, r8
      5a:      	shl	rax, 0x6
      5e:      	lea	r9, [rdx + rax]
      62:      	add	rax, rcx
      65:      	cmp	rdx, rax
      68:      	setb	al
      6b:      	cmp	rcx, r9
      6e:      	setb	r9b
      72:      	test	al, r9b
      75:      	je	0x193 <mag_inverse_Quatd2_independent+0x193>
      7b:      	xor	eax, eax
      7d:      	sub	r8, rax
      80:      	shl	rax, 0x6
      84:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x8d <mag_inverse_Quatd2_independent+0x8d>
		0000000000000089:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
      8d:      	nop	dword ptr [rax]
      90:      	vmovupd	xmm1, xmmword ptr [rcx + rax]
      95:      	vmovupd	xmm2, xmmword ptr [rcx + rax + 0x10]
      9b:      	vxorpd	xmm3, xmm2, xmm0
      9f:      	vmulpd	xmm4, xmm2, xmm2
      a3:      	vmulpd	xmm5, xmm1, xmm1
      a7:      	vshufpd	xmm6, xmm5, xmm5, 0x1   # xmm6 = xmm5[1,0]
      ac:      	vaddpd	xmm5, xmm5, xmm6
      b0:      	vaddpd	xmm5, xmm5, xmm4
      b4:      	vshufpd	xmm4, xmm4, xmm4, 0x1   # xmm4 = xmm4[1,0]
      b9:      	vaddpd	xmm4, xmm5, xmm4
      bd:      	vbroadcastsd	ymm3, xmm3
      c2:      	vinsertf128	ymm2, ymm0, xmm2, 0x1
      c8:      	vunpckhpd	ymm2, ymm3, ymm2 # ymm2 = ymm3[1],ymm2[1],ymm3[3],ymm2[3]
      cc:      	vxorpd	ymm1, ymm1, ymm0
      d0:      	vblendpd	ymm1, ymm1, ymm2, 0xc   # ymm1 = ymm1[0,1],ymm2[2,3]
      d6:      	vbroadcastsd	ymm2, xmm4
      db:      	vdivpd	ymm1, ymm1, ymm2
      df:      	vmovupd	ymmword ptr [rdx + rax], ymm1
      e4:      	vmovupd	xmm1, xmmword ptr [rcx + rax + 0x20]
      ea:      	vmovupd	xmm2, xmmword ptr [rcx + rax + 0x30]
      f0:      	vxorpd	xmm3, xmm2, xmm0
      f4:      	vmulpd	xmm4, xmm2, xmm2
      f8:      	vmulpd	xmm5, xmm1, xmm1
      fc:      	vshufpd	xmm6, xmm5, xmm5, 0x1   # xmm6 = xmm5[1,0]
     101:      	vaddpd	xmm5, xmm5, xmm6
     105:      	vaddpd	xmm5, xmm5, xmm4
     109:      	vshufpd	xmm4, xmm4, xmm4, 0x1   # xmm4 = xmm4[1,0]
     10e:      	vaddpd	xmm4, xmm5, xmm4
     112:      	vbroadcastsd	ymm3, xmm3
     117:      	vinsertf128	ymm2, ymm0, xmm2, 0x1
     11d:      	vunpckhpd	ymm2, ymm3, ymm2 # ymm2 = ymm3[1],ymm2[1],ymm3[3],ymm2[3]
     121:      	vxorpd	ymm1, ymm1, ymm0
     125:      	vblendpd	ymm1, ymm1, ymm2, 0xc   # ymm1 = ymm1[0,1],ymm2[2,3]
     12b:      	vbroadcastsd	ymm2, xmm4
     130:      	vdivpd	ymm1, ymm1, ymm2
     134:      	vmovupd	ymmword ptr [rdx + rax + 0x20], ymm1
     13a:      	add	rax, 0x40
     13e:      	dec	r8
     141:      	jne	0x90 <mag_inverse_Quatd2_independent+0x90>
     147:      	vmovaps	xmm6, xmmword ptr [rsp]
     14c:      	vmovaps	xmm7, xmmword ptr [rsp + 0x10]
     152:      	vmovaps	xmm8, xmmword ptr [rsp + 0x20]
     158:      	vmovaps	xmm9, xmmword ptr [rsp + 0x30]
     15e:      	vmovaps	xmm10, xmmword ptr [rsp + 0x40]
     164:      	vmovaps	xmm11, xmmword ptr [rsp + 0x50]
     16a:      	vmovaps	xmm12, xmmword ptr [rsp + 0x60]
     170:      	vmovaps	xmm13, xmmword ptr [rsp + 0x70]
     176:      	vmovaps	xmm14, xmmword ptr [rsp + 0x80]
     17f:      	vmovaps	xmm15, xmmword ptr [rsp + 0x90]
     188:      	add	rsp, 0xa8
     18f:      	vzeroupper
     192:      	ret
     193:      	mov	rax, r8
     196:      	and	rax, -0x4
     19a:      	xor	r9d, r9d
     19d:      	vbroadcastsd	ymm0, qword ptr [rip] # 0x1a6 <mag_inverse_Quatd2_independent+0x1a6>
		00000000000001a2:  IMAGE_REL_AMD64_REL32	__real@8000000000000000
     1a6:      	mov	r10, rax
     1a9:      	nop	dword ptr [rax]
     1b0:      	vmovsd	xmm1, qword ptr [rcx + r9 + 0x80]
     1ba:      	vmovhpd	xmm1, xmm1, qword ptr [rcx + r9 + 0xc0] # xmm1 = xmm1[0],mem[0]
     1c4:      	vmovsd	xmm2, qword ptr [rcx + r9]
     1ca:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x8]
     1d1:      	vmovsd	xmm4, qword ptr [rcx + r9 + 0x10]
     1d8:      	vmovsd	xmm5, qword ptr [rcx + r9 + 0x18]
     1df:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + r9 + 0x40] # xmm2 = xmm2[0],mem[0]
     1e6:      	vinsertf128	ymm1, ymm2, xmm1, 0x1
     1ec:      	vmovsd	xmm2, qword ptr [rcx + r9 + 0x88]
     1f6:      	vmovhpd	xmm2, xmm2, qword ptr [rcx + r9 + 0xc8] # xmm2 = xmm2[0],mem[0]
     200:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0x48] # xmm3 = xmm3[0],mem[0]
     207:      	vinsertf128	ymm2, ymm3, xmm2, 0x1
     20d:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x90]
     217:      	vmovhpd	xmm3, xmm3, qword ptr [rcx + r9 + 0xd0] # xmm3 = xmm3[0],mem[0]
     221:      	vmovhpd	xmm4, xmm4, qword ptr [rcx + r9 + 0x50] # xmm4 = xmm4[0],mem[0]
     228:      	vinsertf128	ymm6, ymm4, xmm3, 0x1
     22e:      	vmovsd	xmm3, qword ptr [rcx + r9 + 0x98]
     238:      	vmovhpd	xmm4, xmm3, qword ptr [rcx + r9 + 0xd8] # xmm4 = xmm3[0],mem[0]
     242:      	vxorpd	ymm3, ymm6, ymm0
     246:      	vmovhpd	xmm5, xmm5, qword ptr [rcx + r9 + 0x58] # xmm5 = xmm5[0],mem[0]
     24d:      	vinsertf128	ymm4, ymm5, xmm4, 0x1
     253:      	vmulpd	ymm5, ymm1, ymm1
     257:      	vmulpd	ymm7, ymm2, ymm2
     25b:      	vaddpd	ymm5, ymm5, ymm7
     25f:      	vmulpd	ymm6, ymm6, ymm6
     263:      	vaddpd	ymm5, ymm5, ymm6
     267:      	vmovsd	xmm6, qword ptr [rcx + r9 + 0xa0]
     271:      	vmovhpd	xmm6, xmm6, qword ptr [rcx + r9 + 0xe0] # xmm6 = xmm6[0],mem[0]
     27b:      	vmulpd	ymm7, ymm4, ymm4
     27f:      	vmovsd	xmm8, qword ptr [rcx + r9 + 0x20]
     286:      	vmovhpd	xmm8, xmm8, qword ptr [rcx + r9 + 0x60] # xmm8 = xmm8[0],mem[0]
     28d:      	vaddpd	ymm5, ymm5, ymm7
     291:      	vmovsd	xmm7, qword ptr [rcx + r9 + 0xa8]
     29b:      	vmovhpd	xmm7, xmm7, qword ptr [rcx + r9 + 0xe8] # xmm7 = xmm7[0],mem[0]
     2a5:      	vinsertf128	ymm6, ymm8, xmm6, 0x1
     2ab:      	vmovsd	xmm8, qword ptr [rcx + r9 + 0x28]
     2b2:      	vmovhpd	xmm8, xmm8, qword ptr [rcx + r9 + 0x68] # xmm8 = xmm8[0],mem[0]
     2b9:      	vinsertf128	ymm7, ymm8, xmm7, 0x1
     2bf:      	vmovsd	xmm8, qword ptr [rcx + r9 + 0xb0]
     2c9:      	vmovhpd	xmm8, xmm8, qword ptr [rcx + r9 + 0xf0] # xmm8 = xmm8[0],mem[0]
     2d3:      	vmovsd	xmm9, qword ptr [rcx + r9 + 0x30]
     2da:      	vmovhpd	xmm9, xmm9, qword ptr [rcx + r9 + 0x70] # xmm9 = xmm9[0],mem[0]
     2e1:      	vinsertf128	ymm8, ymm9, xmm8, 0x1
     2e7:      	vmovsd	xmm9, qword ptr [rcx + r9 + 0xb8]
     2f1:      	vmovhpd	xmm9, xmm9, qword ptr [rcx + r9 + 0xf8] # xmm9 = xmm9[0],mem[0]
     2fb:      	vmovsd	xmm10, qword ptr [rcx + r9 + 0x38]
     302:      	vmovhpd	xmm10, xmm10, qword ptr [rcx + r9 + 0x78] # xmm10 = xmm10[0],mem[0]
     309:      	vinsertf128	ymm9, ymm10, xmm9, 0x1
     30f:      	vmulpd	ymm10, ymm6, ymm6
     313:      	vmulpd	ymm11, ymm7, ymm7
     317:      	vaddpd	ymm10, ymm10, ymm11
     31c:      	vmulpd	ymm11, ymm8, ymm8
     321:      	vaddpd	ymm10, ymm10, ymm11
     326:      	vxorpd	ymm1, ymm1, ymm0
     32a:      	vdivpd	ymm1, ymm1, ymm5
     32e:      	vxorpd	ymm2, ymm2, ymm0
     332:      	vdivpd	ymm2, ymm2, ymm5
     336:      	vmulpd	ymm11, ymm9, ymm9
     33b:      	vdivpd	ymm12, ymm4, ymm5
     33f:      	vaddpd	ymm4, ymm10, ymm11
     344:      	vdivpd	ymm5, ymm3, ymm5
     348:      	vxorpd	ymm3, ymm6, ymm0
     34c:      	vdivpd	ymm3, ymm3, ymm4
     350:      	vxorpd	ymm6, ymm7, ymm0
     354:      	vdivpd	ymm6, ymm6, ymm4
     358:      	vdivpd	ymm7, ymm9, ymm4
     35c:      	vxorpd	ymm8, ymm8, ymm0
     360:      	vdivpd	ymm8, ymm8, ymm4
     364:      	vunpcklpd	ymm4, ymm5, ymm12 # ymm4 = ymm5[0],ymm12[0],ymm5[2],ymm12[2]
     369:      	vextractf128	xmm9, ymm2, 0x1
     36f:      	vextractf128	xmm10, ymm1, 0x1
     375:      	vunpcklpd	xmm11, xmm10, xmm9 # xmm11 = xmm10[0],xmm9[0]
     37a:      	vblendpd	ymm4, ymm11, ymm4, 0xc  # ymm4 = ymm11[0,1],ymm4[2,3]
     380:      	vunpcklpd	ymm11, ymm8, ymm7 # ymm11 = ymm8[0],ymm7[0],ymm8[2],ymm7[2]
     384:      	vextractf128	xmm13, ymm6, 0x1
     38a:      	vextractf128	xmm14, ymm3, 0x1
     390:      	vunpcklpd	xmm15, xmm14, xmm13 # xmm15 = xmm14[0],xmm13[0]
     395:      	vblendpd	ymm11, ymm15, ymm11, 0xc # ymm11 = ymm15[0,1],ymm11[2,3]
     39b:      	vunpckhpd	ymm15, ymm5, ymm12 # ymm15 = ymm5[1],ymm12[1],ymm5[3],ymm12[3]
     3a0:      	vunpckhpd	xmm9, xmm10, xmm9 # xmm9 = xmm10[1],xmm9[1]
     3a5:      	vblendpd	ymm9, ymm9, ymm15, 0xc  # ymm9 = ymm9[0,1],ymm15[2,3]
     3ab:      	vunpckhpd	ymm10, ymm8, ymm7 # ymm10 = ymm8[1],ymm7[1],ymm8[3],ymm7[3]
     3af:      	vunpckhpd	xmm13, xmm14, xmm13 # xmm13 = xmm14[1],xmm13[1]
     3b4:      	vblendpd	ymm10, ymm13, ymm10, 0xc # ymm10 = ymm13[0,1],ymm10[2,3]
     3ba:      	vinsertf128	ymm2, ymm2, xmm12, 0x1
     3c0:      	vinsertf128	ymm1, ymm1, xmm5, 0x1
     3c6:      	vunpcklpd	ymm5, ymm1, ymm2 # ymm5 = ymm1[0],ymm2[0],ymm1[2],ymm2[2]
     3ca:      	vinsertf128	ymm6, ymm6, xmm7, 0x1
     3d0:      	vinsertf128	ymm3, ymm3, xmm8, 0x1
     3d6:      	vunpcklpd	ymm7, ymm3, ymm6 # ymm7 = ymm3[0],ymm6[0],ymm3[2],ymm6[2]
     3da:      	vunpckhpd	ymm1, ymm1, ymm2 # ymm1 = ymm1[1],ymm2[1],ymm1[3],ymm2[3]
     3de:      	vunpckhpd	ymm2, ymm3, ymm6 # ymm2 = ymm3[1],ymm6[1],ymm3[3],ymm6[3]
     3e2:      	vmovupd	ymmword ptr [rdx + r9 + 0x60], ymm2
     3e9:      	vmovupd	ymmword ptr [rdx + r9 + 0x40], ymm1
     3f0:      	vmovupd	ymmword ptr [rdx + r9 + 0x20], ymm7
     3f7:      	vmovupd	ymmword ptr [rdx + r9], ymm5
     3fd:      	vmovupd	ymmword ptr [rdx + r9 + 0xe0], ymm10
     407:      	vmovupd	ymmword ptr [rdx + r9 + 0xc0], ymm9
     411:      	vmovupd	ymmword ptr [rdx + r9 + 0xa0], ymm11
     41b:      	vmovupd	ymmword ptr [rdx + r9 + 0x80], ymm4
     425:      	add	r9, 0x100
     42c:      	add	r10, -0x4
     430:      	jne	0x1b0 <mag_inverse_Quatd2_independent+0x1b0>
     436:      	cmp	r8, rax
     439:      	je	0x147 <mag_inverse_Quatd2_independent+0x147>
     43f:      	jmp	0x7d <mag_inverse_Quatd2_independent+0x7d>

