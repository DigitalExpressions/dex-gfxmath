
D:\Projects\Graphics\Modo\DEX\dex-gfxmath\work\vec3-build\sse2\call-control.obj:	file format coff-x86-64

Disassembly of section .text:

0000000000000000 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x60
       b:      	mov	rdi, r8
       e:      	mov	rsi, rcx
      11:      	mov	rax, qword ptr [rip]    # 0x18 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x18>
		0000000000000014:  IMAGE_REL_AMD64_REL32	__security_cookie
      18:      	xor	rax, rsp
      1b:      	mov	qword ptr [rsp + 0x58], rax
      20:      	lea	rdx, [rsp + 0x2c]
      25:      	mov	rcx, r8
      28:      	call	qword ptr [rip]         # 0x2e <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x2e>
		000000000000002a:  IMAGE_REL_AMD64_REL32	__imp_?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ
      2e:      	movups	xmm0, xmmword ptr [rsp + 0x2c]
      33:      	movups	xmm1, xmmword ptr [rsp + 0x3c]
      38:      	movups	xmm2, xmmword ptr [rsp + 0x48]
      3d:      	movups	xmmword ptr [rsi + 0x48], xmm2
      41:      	movups	xmmword ptr [rsi + 0x3c], xmm1
      45:      	movups	xmmword ptr [rsi + 0x2c], xmm0
      49:      	call	qword ptr [rip]         # 0x4f <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x4f>
		000000000000004b:  IMAGE_REL_AMD64_REL32	__imp__W_Getdays
      4f:      	test	rax, rax
      52:      	je	0x6d <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x6d>
      54:      	lea	rcx, [rdi + 0x28]
      58:      	mov	rdx, rax
      5b:      	mov	rbx, rax
      5e:      	call	qword ptr [rip]         # 0x64 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x64>
		0000000000000060:  IMAGE_REL_AMD64_REL32	__imp_??4?$_Yarn@_W@std@@QEAAAEAV01@PEB_W@Z
      64:      	mov	rcx, rbx
      67:      	call	qword ptr [rip]         # 0x6d <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x6d>
		0000000000000069:  IMAGE_REL_AMD64_REL32	__imp_free
      6d:      	mov	rax, qword ptr [rdi + 0x28]
      71:      	test	rax, rax
      74:      	lea	rbx, [rip]              # 0x7b <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	??_C@_1KM@LPDIELBN@?$AA?3?$AAS?$AAu?$AAn?$AA?3?$AAS?$AAu?$AAn?$AAd?$AAa?$AAy?$AA?3?$AAM?$AAo?$AAn?$AA?3?$AAM?$AAo?$AAn?$AAd?$AAa?$AAy?$AA?3?$AAT?$AAu?$AAe?$AA?3?$AAT?$AAu?$AAe?$AAs?$AAd@
      7b:      	cmovne	rbx, rax
      7f:      	mov	rcx, rbx
      82:      	call	qword ptr [rip]         # 0x88 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x88>
		0000000000000084:  IMAGE_REL_AMD64_REL32	__imp_wcslen
      88:      	mov	r14, rax
      8b:      	inc	r14
      8e:      	mov	edx, 0x2
      93:      	mov	rcx, r14
      96:      	call	qword ptr [rip]         # 0x9c <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x9c>
		0000000000000098:  IMAGE_REL_AMD64_REL32	__imp_calloc
      9c:      	test	rax, rax
      9f:      	je	0x17e <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x17e>
      a5:      	mov	r15, rax
      a8:      	add	r14, r14
      ab:      	mov	rcx, rax
      ae:      	mov	rdx, rbx
      b1:      	mov	r8, r14
      b4:      	call	0xb9 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xb9>
		00000000000000b5:  IMAGE_REL_AMD64_REL32	memcpy
      b9:      	mov	qword ptr [rsi + 0x10], r15
      bd:      	call	qword ptr [rip]         # 0xc3 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xc3>
		00000000000000bf:  IMAGE_REL_AMD64_REL32	__imp__W_Getmonths
      c3:      	test	rax, rax
      c6:      	je	0xe1 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xe1>
      c8:      	lea	rcx, [rdi + 0x38]
      cc:      	mov	rdx, rax
      cf:      	mov	rbx, rax
      d2:      	call	qword ptr [rip]         # 0xd8 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	__imp_??4?$_Yarn@_W@std@@QEAAAEAV01@PEB_W@Z
      d8:      	mov	rcx, rbx
      db:      	call	qword ptr [rip]         # 0xe1 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xe1>
		00000000000000dd:  IMAGE_REL_AMD64_REL32	__imp_free
      e1:      	mov	rax, qword ptr [rdi + 0x38]
      e5:      	test	rax, rax
      e8:      	lea	rdi, [rip]              # 0xef <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xef>
		00000000000000eb:  IMAGE_REL_AMD64_REL32	??_C@_1BAO@JIKOGLKA@?$AA?3?$AAJ?$AAa?$AAn?$AA?3?$AAJ?$AAa?$AAn?$AAu?$AAa?$AAr?$AAy?$AA?3?$AAF?$AAe?$AAb?$AA?3?$AAF?$AAe?$AAb?$AAr?$AAu?$AAa?$AAr?$AAy?$AA?3?$AAM?$AAa?$AAr?$AA?3?$AAM?$AAa@
      ef:      	cmovne	rdi, rax
      f3:      	mov	rcx, rdi
      f6:      	call	qword ptr [rip]         # 0xfc <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xfc>
		00000000000000f8:  IMAGE_REL_AMD64_REL32	__imp_wcslen
      fc:      	mov	rbx, rax
      ff:      	inc	rbx
     102:      	mov	edx, 0x2
     107:      	mov	rcx, rbx
     10a:      	call	qword ptr [rip]         # 0x110 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x110>
		000000000000010c:  IMAGE_REL_AMD64_REL32	__imp_calloc
     110:      	test	rax, rax
     113:      	je	0x17e <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x17e>
     115:      	mov	r14, rax
     118:      	add	rbx, rbx
     11b:      	mov	rcx, rax
     11e:      	mov	rdx, rdi
     121:      	mov	r8, rbx
     124:      	call	0x129 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x129>
		0000000000000125:  IMAGE_REL_AMD64_REL32	memcpy
     129:      	mov	qword ptr [rsi + 0x18], r14
     12d:      	mov	ecx, 0xd
     132:      	mov	edx, 0x2
     137:      	call	qword ptr [rip]         # 0x13d <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x13d>
		0000000000000139:  IMAGE_REL_AMD64_REL32	__imp_calloc
     13d:      	test	rax, rax
     140:      	je	0x17e <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x17e>
     142:      	movups	xmm0, xmmword ptr [rip + 0xa] # 0x153 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x153>
		0000000000000145:  IMAGE_REL_AMD64_REL32	??_C@_1BK@MHIKGOKE@?$AA?3?$AAA?$AAM?$AA?3?$AAa?$AAm?$AA?3?$AAP?$AAM?$AA?3?$AAp?$AAm?$AA?$AA@
     149:      	movups	xmmword ptr [rax + 0xa], xmm0
     14d:      	movups	xmm0, xmmword ptr [rip] # 0x154 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x154>
		0000000000000150:  IMAGE_REL_AMD64_REL32	??_C@_1BK@MHIKGOKE@?$AA?3?$AAA?$AAM?$AA?3?$AAa?$AAm?$AA?3?$AAP?$AAM?$AA?3?$AAp?$AAm?$AA?$AA@
     154:      	movups	xmmword ptr [rax], xmm0
     157:      	mov	qword ptr [rsi + 0x20], rax
     15b:      	mov	rcx, qword ptr [rsp + 0x58]
     160:      	xor	rcx, rsp
     163:      	cmp	rcx, qword ptr [rip]    # 0x16a <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x16a>
		0000000000000166:  IMAGE_REL_AMD64_REL32	__security_cookie
     16a:      	jne	0x178 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x178>
     16c:      	add	rsp, 0x60
     170:      	pop	rbx
     171:      	pop	rdi
     172:      	pop	rsi
     173:      	pop	r14
     175:      	pop	r15
     177:      	ret
     178:      	call	0x17d <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x17d>
		0000000000000179:  IMAGE_REL_AMD64_REL32	__security_check_cookie
     17d:      	int3
     17e:      	call	0x183 <??$_Getvals@_W@?$time_get@DV?$istreambuf_iterator@DU?$char_traits@D@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x183>
		000000000000017f:  IMAGE_REL_AMD64_REL32	?_Xbad_alloc@std@@YAXXZ
     183:      	int3

Disassembly of section .text:

0000000000000000 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z>:
       0:      	push	r15
       2:      	push	r14
       4:      	push	rsi
       5:      	push	rdi
       6:      	push	rbx
       7:      	sub	rsp, 0x60
       b:      	mov	rdi, r8
       e:      	mov	rsi, rcx
      11:      	mov	rax, qword ptr [rip]    # 0x18 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x18>
		0000000000000014:  IMAGE_REL_AMD64_REL32	__security_cookie
      18:      	xor	rax, rsp
      1b:      	mov	qword ptr [rsp + 0x58], rax
      20:      	lea	rdx, [rsp + 0x2c]
      25:      	mov	rcx, r8
      28:      	call	qword ptr [rip]         # 0x2e <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x2e>
		000000000000002a:  IMAGE_REL_AMD64_REL32	__imp_?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ
      2e:      	movups	xmm0, xmmword ptr [rsp + 0x2c]
      33:      	movups	xmm1, xmmword ptr [rsp + 0x3c]
      38:      	movups	xmm2, xmmword ptr [rsp + 0x48]
      3d:      	movups	xmmword ptr [rsi + 0x48], xmm2
      41:      	movups	xmmword ptr [rsi + 0x3c], xmm1
      45:      	movups	xmmword ptr [rsi + 0x2c], xmm0
      49:      	call	qword ptr [rip]         # 0x4f <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x4f>
		000000000000004b:  IMAGE_REL_AMD64_REL32	__imp__W_Getdays
      4f:      	test	rax, rax
      52:      	je	0x6d <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x6d>
      54:      	lea	rcx, [rdi + 0x28]
      58:      	mov	rdx, rax
      5b:      	mov	rbx, rax
      5e:      	call	qword ptr [rip]         # 0x64 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x64>
		0000000000000060:  IMAGE_REL_AMD64_REL32	__imp_??4?$_Yarn@_W@std@@QEAAAEAV01@PEB_W@Z
      64:      	mov	rcx, rbx
      67:      	call	qword ptr [rip]         # 0x6d <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x6d>
		0000000000000069:  IMAGE_REL_AMD64_REL32	__imp_free
      6d:      	mov	rax, qword ptr [rdi + 0x28]
      71:      	test	rax, rax
      74:      	lea	rbx, [rip]              # 0x7b <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	??_C@_1KM@LPDIELBN@?$AA?3?$AAS?$AAu?$AAn?$AA?3?$AAS?$AAu?$AAn?$AAd?$AAa?$AAy?$AA?3?$AAM?$AAo?$AAn?$AA?3?$AAM?$AAo?$AAn?$AAd?$AAa?$AAy?$AA?3?$AAT?$AAu?$AAe?$AA?3?$AAT?$AAu?$AAe?$AAs?$AAd@
      7b:      	cmovne	rbx, rax
      7f:      	mov	rcx, rbx
      82:      	call	qword ptr [rip]         # 0x88 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x88>
		0000000000000084:  IMAGE_REL_AMD64_REL32	__imp_wcslen
      88:      	mov	r14, rax
      8b:      	inc	r14
      8e:      	mov	edx, 0x2
      93:      	mov	rcx, r14
      96:      	call	qword ptr [rip]         # 0x9c <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x9c>
		0000000000000098:  IMAGE_REL_AMD64_REL32	__imp_calloc
      9c:      	test	rax, rax
      9f:      	je	0x17e <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x17e>
      a5:      	mov	r15, rax
      a8:      	add	r14, r14
      ab:      	mov	rcx, rax
      ae:      	mov	rdx, rbx
      b1:      	mov	r8, r14
      b4:      	call	0xb9 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xb9>
		00000000000000b5:  IMAGE_REL_AMD64_REL32	memcpy
      b9:      	mov	qword ptr [rsi + 0x10], r15
      bd:      	call	qword ptr [rip]         # 0xc3 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xc3>
		00000000000000bf:  IMAGE_REL_AMD64_REL32	__imp__W_Getmonths
      c3:      	test	rax, rax
      c6:      	je	0xe1 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xe1>
      c8:      	lea	rcx, [rdi + 0x38]
      cc:      	mov	rdx, rax
      cf:      	mov	rbx, rax
      d2:      	call	qword ptr [rip]         # 0xd8 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xd8>
		00000000000000d4:  IMAGE_REL_AMD64_REL32	__imp_??4?$_Yarn@_W@std@@QEAAAEAV01@PEB_W@Z
      d8:      	mov	rcx, rbx
      db:      	call	qword ptr [rip]         # 0xe1 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xe1>
		00000000000000dd:  IMAGE_REL_AMD64_REL32	__imp_free
      e1:      	mov	rax, qword ptr [rdi + 0x38]
      e5:      	test	rax, rax
      e8:      	lea	rdi, [rip]              # 0xef <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xef>
		00000000000000eb:  IMAGE_REL_AMD64_REL32	??_C@_1BAO@JIKOGLKA@?$AA?3?$AAJ?$AAa?$AAn?$AA?3?$AAJ?$AAa?$AAn?$AAu?$AAa?$AAr?$AAy?$AA?3?$AAF?$AAe?$AAb?$AA?3?$AAF?$AAe?$AAb?$AAr?$AAu?$AAa?$AAr?$AAy?$AA?3?$AAM?$AAa?$AAr?$AA?3?$AAM?$AAa@
      ef:      	cmovne	rdi, rax
      f3:      	mov	rcx, rdi
      f6:      	call	qword ptr [rip]         # 0xfc <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0xfc>
		00000000000000f8:  IMAGE_REL_AMD64_REL32	__imp_wcslen
      fc:      	mov	rbx, rax
      ff:      	inc	rbx
     102:      	mov	edx, 0x2
     107:      	mov	rcx, rbx
     10a:      	call	qword ptr [rip]         # 0x110 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x110>
		000000000000010c:  IMAGE_REL_AMD64_REL32	__imp_calloc
     110:      	test	rax, rax
     113:      	je	0x17e <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x17e>
     115:      	mov	r14, rax
     118:      	add	rbx, rbx
     11b:      	mov	rcx, rax
     11e:      	mov	rdx, rdi
     121:      	mov	r8, rbx
     124:      	call	0x129 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x129>
		0000000000000125:  IMAGE_REL_AMD64_REL32	memcpy
     129:      	mov	qword ptr [rsi + 0x18], r14
     12d:      	mov	ecx, 0xd
     132:      	mov	edx, 0x2
     137:      	call	qword ptr [rip]         # 0x13d <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x13d>
		0000000000000139:  IMAGE_REL_AMD64_REL32	__imp_calloc
     13d:      	test	rax, rax
     140:      	je	0x17e <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x17e>
     142:      	movups	xmm0, xmmword ptr [rip + 0xa] # 0x153 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x153>
		0000000000000145:  IMAGE_REL_AMD64_REL32	??_C@_1BK@MHIKGOKE@?$AA?3?$AAA?$AAM?$AA?3?$AAa?$AAm?$AA?3?$AAP?$AAM?$AA?3?$AAp?$AAm?$AA?$AA@
     149:      	movups	xmmword ptr [rax + 0xa], xmm0
     14d:      	movups	xmm0, xmmword ptr [rip] # 0x154 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x154>
		0000000000000150:  IMAGE_REL_AMD64_REL32	??_C@_1BK@MHIKGOKE@?$AA?3?$AAA?$AAM?$AA?3?$AAa?$AAm?$AA?3?$AAP?$AAM?$AA?3?$AAp?$AAm?$AA?$AA@
     154:      	movups	xmmword ptr [rax], xmm0
     157:      	mov	qword ptr [rsi + 0x20], rax
     15b:      	mov	rcx, qword ptr [rsp + 0x58]
     160:      	xor	rcx, rsp
     163:      	cmp	rcx, qword ptr [rip]    # 0x16a <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x16a>
		0000000000000166:  IMAGE_REL_AMD64_REL32	__security_cookie
     16a:      	jne	0x178 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x178>
     16c:      	add	rsp, 0x60
     170:      	pop	rbx
     171:      	pop	rdi
     172:      	pop	rsi
     173:      	pop	r14
     175:      	pop	r15
     177:      	ret
     178:      	call	0x17d <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x17d>
		0000000000000179:  IMAGE_REL_AMD64_REL32	__security_check_cookie
     17d:      	int3
     17e:      	call	0x183 <??$_Getvals@_W@?$time_get@_WV?$istreambuf_iterator@_WU?$char_traits@_W@std@@@std@@@std@@IEAAX_WAEBV_Locinfo@1@@Z+0x183>
		000000000000017f:  IMAGE_REL_AMD64_REL32	?_Xbad_alloc@std@@YAXXZ
     183:      	int3

Disassembly of section .text:

0000000000000000 <control_dex_get>:
       0:      	sub	rsp, 0x68
       4:      	test	r8, r8
       7:      	je	0xa8 <control_dex_get+0xa8>
       d:      	lea	rax, [rsp + 0x20]
      12:      	add	rcx, 0x40
      16:      	xor	r9d, r9d
      19:      	nop	dword ptr [rax]
      20:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x40]
      26:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x30]
      2c:      	movaps	xmmword ptr [rsp + 0x10], xmm1
      31:      	movaps	xmmword ptr [rsp], xmm0
      35:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x20]
      3b:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x10]
      41:      	movaps	xmmword ptr [rax + 0x10], xmm1
      45:      	movaps	xmmword ptr [rax], xmm0
      48:      	movaps	xmm0, xmmword ptr [rcx + r9]
      4d:      	movaps	xmm1, xmmword ptr [rcx + r9 + 0x10]
      53:      	movaps	xmmword ptr [rax + 0x30], xmm1
      57:      	movaps	xmmword ptr [rax + 0x20], xmm0
      5b:      	movaps	xmm0, xmmword ptr [rsp + 0x50]
      60:      	movaps	xmmword ptr [rdx + r9 + 0x50], xmm0
      66:      	movaps	xmm0, xmmword ptr [rsp + 0x40]
      6b:      	movaps	xmmword ptr [rdx + r9 + 0x40], xmm0
      71:      	movaps	xmm0, xmmword ptr [rsp]
      75:      	movaps	xmm1, xmmword ptr [rsp + 0x10]
      7a:      	movaps	xmm2, xmmword ptr [rsp + 0x20]
      7f:      	movaps	xmm3, xmmword ptr [rsp + 0x30]
      84:      	movaps	xmmword ptr [rdx + r9 + 0x30], xmm3
      8a:      	movaps	xmmword ptr [rdx + r9 + 0x20], xmm2
      90:      	movaps	xmmword ptr [rdx + r9 + 0x10], xmm1
      96:      	movaps	xmmword ptr [rdx + r9], xmm0
      9b:      	add	r9, 0x60
      9f:      	dec	r8
      a2:      	jne	0x20 <control_dex_get+0x20>
      a8:      	add	rsp, 0x68
      ac:      	ret

Disassembly of section .text:

0000000000000000 <control_dex_load>:
       0:      	test	r8, r8
       3:      	je	0x53 <control_dex_load+0x53>
       5:      	mov	eax, 0x40
       a:      	nop	word ptr [rax + rax]
      10:      	movaps	xmm0, xmmword ptr [rcx + rax - 0x40]
      15:      	movaps	xmm1, xmmword ptr [rcx + rax - 0x30]
      1a:      	movaps	xmmword ptr [rdx + rax - 0x30], xmm1
      1f:      	movaps	xmmword ptr [rdx + rax - 0x40], xmm0
      24:      	movaps	xmm0, xmmword ptr [rcx + rax - 0x20]
      29:      	movaps	xmm1, xmmword ptr [rcx + rax - 0x10]
      2e:      	movaps	xmmword ptr [rdx + rax - 0x20], xmm0
      33:      	movaps	xmmword ptr [rdx + rax - 0x10], xmm1
      38:      	movaps	xmm0, xmmword ptr [rcx + rax]
      3c:      	movaps	xmm1, xmmword ptr [rcx + rax + 0x10]
      41:      	movaps	xmmword ptr [rdx + rax], xmm0
      45:      	movaps	xmmword ptr [rdx + rax + 0x10], xmm1
      4a:      	add	rax, 0x60
      4e:      	dec	r8
      51:      	jne	0x10 <control_dex_load+0x10>
      53:      	ret

Disassembly of section .text:

0000000000000000 <control_dex_load_return>:
       0:      	sub	rsp, 0x88
       7:      	mov	rax, qword ptr [rip]    # 0xe <control_dex_load_return+0xe>
		000000000000000a:  IMAGE_REL_AMD64_REL32	__security_cookie
       e:      	xor	rax, rsp
      11:      	mov	qword ptr [rsp + 0x80], rax
      19:      	test	r8, r8
      1c:      	je	0xba <control_dex_load_return+0xba>
      22:      	lea	rax, [rsp + 0x40]
      27:      	add	rcx, 0x40
      2b:      	xor	r9d, r9d
      2e:      	nop
      30:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x40]
      36:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x30]
      3c:      	movaps	xmmword ptr [rsp + 0x30], xmm1
      41:      	movaps	xmmword ptr [rsp + 0x20], xmm0
      46:      	movaps	xmm0, xmmword ptr [rcx + r9 - 0x20]
      4c:      	movaps	xmm1, xmmword ptr [rcx + r9 - 0x10]
      52:      	movaps	xmmword ptr [rax + 0x10], xmm1
      56:      	movaps	xmmword ptr [rax], xmm0
      59:      	movaps	xmm0, xmmword ptr [rcx + r9]
      5e:      	movaps	xmm1, xmmword ptr [rcx + r9 + 0x10]
      64:      	movaps	xmmword ptr [rax + 0x30], xmm1
      68:      	movaps	xmmword ptr [rax + 0x20], xmm0
      6c:      	movaps	xmm0, xmmword ptr [rsp + 0x70]
      71:      	movaps	xmmword ptr [rdx + r9 + 0x50], xmm0
      77:      	movaps	xmm0, xmmword ptr [rsp + 0x60]
      7c:      	movaps	xmmword ptr [rdx + r9 + 0x40], xmm0
      82:      	movaps	xmm0, xmmword ptr [rsp + 0x20]
      87:      	movaps	xmm1, xmmword ptr [rsp + 0x30]
      8c:      	movaps	xmm2, xmmword ptr [rsp + 0x40]
      91:      	movaps	xmm3, xmmword ptr [rsp + 0x50]
      96:      	movaps	xmmword ptr [rdx + r9 + 0x30], xmm3
      9c:      	movaps	xmmword ptr [rdx + r9 + 0x20], xmm2
      a2:      	movaps	xmmword ptr [rdx + r9 + 0x10], xmm1
      a8:      	movaps	xmmword ptr [rdx + r9], xmm0
      ad:      	add	r9, 0x60
      b1:      	dec	r8
      b4:      	jne	0x30 <control_dex_load_return+0x30>
      ba:      	mov	rcx, qword ptr [rsp + 0x80]
      c2:      	xor	rcx, rsp
      c5:      	cmp	rcx, qword ptr [rip]    # 0xcc <control_dex_load_return+0xcc>
		00000000000000c8:  IMAGE_REL_AMD64_REL32	__security_cookie
      cc:      	jne	0xd6 <control_dex_load_return+0xd6>
      ce:      	add	rsp, 0x88
      d5:      	ret
      d6:      	call	0xdb <control_dex_load_return+0xdb>
		00000000000000d7:  IMAGE_REL_AMD64_REL32	__security_check_cookie
      db:      	int3

Disassembly of section .text:

0000000000000000 <control_mag_get>:
       0:      	test	r8, r8
       3:      	je	0xdb <control_mag_get+0xdb>
       9:      	mov	eax, 0x5c
       e:      	nop
      10:      	movss	xmm0, dword ptr [rcx + rax - 0x54]
      16:      	movsd	xmm1, qword ptr [rcx + rax - 0x5c]
      1c:      	movsd	qword ptr [rdx + rax - 0x5c], xmm1
      22:      	movss	dword ptr [rdx + rax - 0x54], xmm0
      28:      	movss	xmm0, dword ptr [rcx + rax - 0x48]
      2e:      	movsd	xmm1, qword ptr [rcx + rax - 0x50]
      34:      	movsd	qword ptr [rdx + rax - 0x50], xmm1
      3a:      	movss	dword ptr [rdx + rax - 0x48], xmm0
      40:      	movss	xmm0, dword ptr [rcx + rax - 0x3c]
      46:      	movsd	xmm1, qword ptr [rcx + rax - 0x44]
      4c:      	movsd	qword ptr [rdx + rax - 0x44], xmm1
      52:      	movss	dword ptr [rdx + rax - 0x3c], xmm0
      58:      	movss	xmm0, dword ptr [rcx + rax - 0x30]
      5e:      	movsd	xmm1, qword ptr [rcx + rax - 0x38]
      64:      	movsd	qword ptr [rdx + rax - 0x38], xmm1
      6a:      	movss	dword ptr [rdx + rax - 0x30], xmm0
      70:      	movss	xmm0, dword ptr [rcx + rax - 0x24]
      76:      	movsd	xmm1, qword ptr [rcx + rax - 0x2c]
      7c:      	movsd	qword ptr [rdx + rax - 0x2c], xmm1
      82:      	movss	dword ptr [rdx + rax - 0x24], xmm0
      88:      	movss	xmm0, dword ptr [rcx + rax - 0x18]
      8e:      	movsd	xmm1, qword ptr [rcx + rax - 0x20]
      94:      	movsd	qword ptr [rdx + rax - 0x20], xmm1
      9a:      	movss	dword ptr [rdx + rax - 0x18], xmm0
      a0:      	movss	xmm0, dword ptr [rcx + rax - 0xc]
      a6:      	movsd	xmm1, qword ptr [rcx + rax - 0x14]
      ac:      	movsd	qword ptr [rdx + rax - 0x14], xmm1
      b2:      	movss	dword ptr [rdx + rax - 0xc], xmm0
      b8:      	movss	xmm0, dword ptr [rcx + rax]
      bd:      	movsd	xmm1, qword ptr [rcx + rax - 0x8]
      c3:      	movsd	qword ptr [rdx + rax - 0x8], xmm1
      c9:      	movss	dword ptr [rdx + rax], xmm0
      ce:      	add	rax, 0x60
      d2:      	dec	r8
      d5:      	jne	0x10 <control_mag_get+0x10>
      db:      	ret

Disassembly of section .text:

0000000000000000 <control_dex_sin>:
       0:      	push	rbp
       1:      	push	r15
       3:      	push	r14
       5:      	push	r13
       7:      	push	r12
       9:      	push	rsi
       a:      	push	rdi
       b:      	push	rbx
       c:      	sub	rsp, 0x1f8
      13:      	lea	rbp, [rsp + 0x80]
      1b:      	movapd	xmmword ptr [rbp + 0x160], xmm15
      24:      	movapd	xmmword ptr [rbp + 0x150], xmm14
      2d:      	movdqa	xmmword ptr [rbp + 0x140], xmm13
      36:      	movapd	xmmword ptr [rbp + 0x130], xmm12
      3f:      	movapd	xmmword ptr [rbp + 0x120], xmm11
      48:      	movapd	xmmword ptr [rbp + 0x110], xmm10
      51:      	movapd	xmmword ptr [rbp + 0x100], xmm9
      5a:      	movapd	xmmword ptr [rbp + 0xf0], xmm8
      63:      	movapd	xmmword ptr [rbp + 0xe0], xmm7
      6b:      	movapd	xmmword ptr [rbp + 0xd0], xmm6
      73:      	mov	qword ptr [rbp + 0xc8], -0x2
      7e:      	test	r8, r8
      81:      	je	0x6f3 <control_dex_sin+0x6f3>
      87:      	mov	rsi, r8
      8a:      	mov	rdi, rdx
      8d:      	mov	rbx, rcx
      90:      	mov	r13d, 0x20
      96:      	lea	r14, [rbp + 0xb0]
      9d:      	lea	r15, [rbp + 0xa0]
      a4:      	lea	r12, [rbp + 0x90]
      ab:      	nop	dword ptr [rax + rax]
      b0:      	movapd	xmm0, xmmword ptr [rbx + r13 - 0x20]
      b7:      	movapd	xmmword ptr [rbp - 0x60], xmm0
      bc:      	andpd	xmm0, xmmword ptr [rip] # 0xc4 <control_dex_sin+0xc4>
		00000000000000c0:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
      c4:      	movapd	xmm13, xmmword ptr [rip] # 0xcd <control_dex_sin+0xcd>
		00000000000000c9:  IMAGE_REL_AMD64_REL32	__xmm@42a2309ce540000042a2309ce5400000
      cd:      	cmpnltpd	xmm13, xmm0
      d3:      	andpd	xmm13, xmm0
      d8:      	movapd	xmm0, xmm13
      dd:      	mulpd	xmm0, xmmword ptr [rip] # 0xe5 <control_dex_sin+0xe5>
		00000000000000e1:  IMAGE_REL_AMD64_REL32	__xmm@3fe45f306dc9c8833fe45f306dc9c883
      e5:      	movapd	xmmword ptr [rbp + 0xa0], xmm0
      ed:      	mov	rcx, r14
      f0:      	mov	rdx, r15
      f3:      	call	0xf8 <control_dex_sin+0xf8>
		00000000000000f4:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
      f8:      	movapd	xmm6, xmmword ptr [rbp + 0xb0]
     100:      	movapd	xmmword ptr [rbp + 0x90], xmm6
     108:      	mov	rcx, r14
     10b:      	mov	rdx, r12
     10e:      	call	0x113 <control_dex_sin+0x113>
		000000000000010f:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     113:      	movaps	xmm0, xmmword ptr [rbp + 0xb0]
     11a:      	movaps	xmmword ptr [rbp - 0x30], xmm0
     11e:      	movapd	xmm0, xmm6
     122:      	mulpd	xmm0, xmmword ptr [rip] # 0x12a <control_dex_sin+0x12a>
		0000000000000126:  IMAGE_REL_AMD64_REL32	__xmm@bc91a62633145c07bc91a62633145c07
     12a:      	movapd	xmm1, xmm6
     12e:      	mulpd	xmm1, xmmword ptr [rip] # 0x136 <control_dex_sin+0x136>
		0000000000000132:  IMAGE_REL_AMD64_REL32	__xmm@be5110b460000000be5110b460000000
     136:      	mulpd	xmm6, xmmword ptr [rip] # 0x13e <control_dex_sin+0x13e>
		000000000000013a:  IMAGE_REL_AMD64_REL32	__xmm@bff921fb50000000bff921fb50000000
     13e:      	addpd	xmm13, xmm6
     143:      	addpd	xmm13, xmm1
     148:      	addpd	xmm13, xmm0
     14d:      	movapd	xmm9, xmm13
     152:      	mulpd	xmm9, xmm13
     157:      	movapd	xmm0, xmm9
     15c:      	mulpd	xmm0, xmmword ptr [rip] # 0x164 <control_dex_sin+0x164>
		0000000000000160:  IMAGE_REL_AMD64_REL32	__xmm@3f8111111110f7d03f8111111110f7d0
     164:      	addpd	xmm0, xmmword ptr [rip] # 0x16c <control_dex_sin+0x16c>
		0000000000000168:  IMAGE_REL_AMD64_REL32	__xmm@bfc5555555555548bfc5555555555548
     16c:      	movapd	xmmword ptr [rbp - 0x40], xmm0
     171:      	movapd	xmm0, xmm9
     176:      	mulpd	xmm0, xmmword ptr [rip] # 0x17e <control_dex_sin+0x17e>
		000000000000017a:  IMAGE_REL_AMD64_REL32	__xmm@3de5d8fd1fd19ccd3de5d8fd1fd19ccd
     17e:      	addpd	xmm0, xmmword ptr [rip] # 0x186 <control_dex_sin+0x186>
		0000000000000182:  IMAGE_REL_AMD64_REL32	__xmm@be5ae5e5a9291f5dbe5ae5e5a9291f5d
     186:      	movapd	xmmword ptr [rbp - 0x10], xmm0
     18b:      	movapd	xmm15, xmm9
     190:      	mulpd	xmm15, xmmword ptr [rip] # 0x199 <control_dex_sin+0x199>
		0000000000000195:  IMAGE_REL_AMD64_REL32	__xmm@3ec71de3567d48a13ec71de3567d48a1
     199:      	addpd	xmm15, xmmword ptr [rip] # 0x1a2 <control_dex_sin+0x1a2>
		000000000000019e:  IMAGE_REL_AMD64_REL32	__xmm@bf2a01a019bfdf03bf2a01a019bfdf03
     1a2:      	movapd	xmm0, xmm9
     1a7:      	mulpd	xmm0, xmmword ptr [rip] # 0x1af <control_dex_sin+0x1af>
		00000000000001ab:  IMAGE_REL_AMD64_REL32	__xmm@bf56c16c16c14f91bf56c16c16c14f91
     1af:      	addpd	xmm0, xmmword ptr [rip] # 0x1b7 <control_dex_sin+0x1b7>
		00000000000001b3:  IMAGE_REL_AMD64_REL32	__xmm@3fa555555555554b3fa555555555554b
     1b7:      	movapd	xmmword ptr [rbp - 0x20], xmm0
     1bc:      	movapd	xmm0, xmm9
     1c1:      	mulpd	xmm0, xmmword ptr [rip] # 0x1c9 <control_dex_sin+0x1c9>
		00000000000001c5:  IMAGE_REL_AMD64_REL32	__xmm@bda8fa49a0861a9bbda8fa49a0861a9b
     1c9:      	addpd	xmm0, xmmword ptr [rip] # 0x1d1 <control_dex_sin+0x1d1>
		00000000000001cd:  IMAGE_REL_AMD64_REL32	__xmm@3e21ee9d7b4e3f053e21ee9d7b4e3f05
     1d1:      	movapd	xmmword ptr [rbp + 0x10], xmm0
     1d6:      	movapd	xmm6, xmm9
     1db:      	mulpd	xmm6, xmmword ptr [rip] # 0x1e3 <control_dex_sin+0x1e3>
		00000000000001df:  IMAGE_REL_AMD64_REL32	__xmm@be927e4f7eac4bc6be927e4f7eac4bc6
     1e3:      	addpd	xmm6, xmmword ptr [rip] # 0x1eb <control_dex_sin+0x1eb>
		00000000000001e7:  IMAGE_REL_AMD64_REL32	__xmm@3efa01a019c844f53efa01a019c844f5
     1eb:      	movapd	xmm0, xmmword ptr [rbx + r13 - 0x10]
     1f2:      	movapd	xmmword ptr [rbp - 0x50], xmm0
     1f7:      	andpd	xmm0, xmmword ptr [rip] # 0x1ff <control_dex_sin+0x1ff>
		00000000000001fb:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
     1ff:      	movapd	xmm14, xmmword ptr [rip] # 0x208 <control_dex_sin+0x208>
		0000000000000204:  IMAGE_REL_AMD64_REL32	__xmm@42a2309ce540000042a2309ce5400000
     208:      	cmpnltpd	xmm14, xmm0
     20e:      	andpd	xmm14, xmm0
     213:      	movapd	xmm0, xmm14
     218:      	mulpd	xmm0, xmmword ptr [rip] # 0x220 <control_dex_sin+0x220>
		000000000000021c:  IMAGE_REL_AMD64_REL32	__xmm@3fe45f306dc9c8833fe45f306dc9c883
     220:      	movapd	xmmword ptr [rbp + 0xa0], xmm0
     228:      	movapd	xmm0, xmm9
     22d:      	mulpd	xmm0, xmmword ptr [rip] # 0x235 <control_dex_sin+0x235>
		0000000000000231:  IMAGE_REL_AMD64_REL32	__xmm@bfe0000000000000bfe0000000000000
     235:      	addpd	xmm0, xmmword ptr [rip] # 0x23d <control_dex_sin+0x23d>
		0000000000000239:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     23d:      	movapd	xmmword ptr [rbp], xmm0
     242:      	mov	rcx, r14
     245:      	mov	rdx, r15
     248:      	call	0x24d <control_dex_sin+0x24d>
		0000000000000249:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     24d:      	movapd	xmm7, xmmword ptr [rbp + 0xb0]
     255:      	movapd	xmmword ptr [rbp + 0x90], xmm7
     25d:      	mov	rcx, r14
     260:      	mov	rdx, r12
     263:      	call	0x268 <control_dex_sin+0x268>
		0000000000000264:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     268:      	movaps	xmm0, xmmword ptr [rbp + 0xb0]
     26f:      	movaps	xmmword ptr [rbp + 0x50], xmm0
     273:      	movapd	xmm0, xmm7
     277:      	mulpd	xmm0, xmmword ptr [rip] # 0x27f <control_dex_sin+0x27f>
		000000000000027b:  IMAGE_REL_AMD64_REL32	__xmm@bc91a62633145c07bc91a62633145c07
     27f:      	movapd	xmm1, xmm7
     283:      	mulpd	xmm1, xmmword ptr [rip] # 0x28b <control_dex_sin+0x28b>
		0000000000000287:  IMAGE_REL_AMD64_REL32	__xmm@be5110b460000000be5110b460000000
     28b:      	mulpd	xmm7, xmmword ptr [rip] # 0x293 <control_dex_sin+0x293>
		000000000000028f:  IMAGE_REL_AMD64_REL32	__xmm@bff921fb50000000bff921fb50000000
     293:      	addpd	xmm14, xmm7
     298:      	addpd	xmm14, xmm1
     29d:      	addpd	xmm14, xmm0
     2a2:      	movapd	xmm12, xmm14
     2a7:      	mulpd	xmm12, xmm14
     2ac:      	movapd	xmm0, xmm12
     2b1:      	mulpd	xmm0, xmmword ptr [rip] # 0x2b9 <control_dex_sin+0x2b9>
		00000000000002b5:  IMAGE_REL_AMD64_REL32	__xmm@3f8111111110f7d03f8111111110f7d0
     2b9:      	addpd	xmm0, xmmword ptr [rip] # 0x2c1 <control_dex_sin+0x2c1>
		00000000000002bd:  IMAGE_REL_AMD64_REL32	__xmm@bfc5555555555548bfc5555555555548
     2c1:      	movapd	xmmword ptr [rbp + 0x40], xmm0
     2c6:      	movapd	xmm11, xmm12
     2cb:      	mulpd	xmm11, xmmword ptr [rip] # 0x2d4 <control_dex_sin+0x2d4>
		00000000000002d0:  IMAGE_REL_AMD64_REL32	__xmm@3de5d8fd1fd19ccd3de5d8fd1fd19ccd
     2d4:      	addpd	xmm11, xmmword ptr [rip] # 0x2dd <control_dex_sin+0x2dd>
		00000000000002d9:  IMAGE_REL_AMD64_REL32	__xmm@be5ae5e5a9291f5dbe5ae5e5a9291f5d
     2dd:      	movapd	xmm8, xmm12
     2e2:      	mulpd	xmm8, xmmword ptr [rip] # 0x2eb <control_dex_sin+0x2eb>
		00000000000002e7:  IMAGE_REL_AMD64_REL32	__xmm@3ec71de3567d48a13ec71de3567d48a1
     2eb:      	addpd	xmm8, xmmword ptr [rip] # 0x2f4 <control_dex_sin+0x2f4>
		00000000000002f0:  IMAGE_REL_AMD64_REL32	__xmm@bf2a01a019bfdf03bf2a01a019bfdf03
     2f4:      	movapd	xmm0, xmm12
     2f9:      	mulpd	xmm0, xmmword ptr [rip] # 0x301 <control_dex_sin+0x301>
		00000000000002fd:  IMAGE_REL_AMD64_REL32	__xmm@bf56c16c16c14f91bf56c16c16c14f91
     301:      	addpd	xmm0, xmmword ptr [rip] # 0x309 <control_dex_sin+0x309>
		0000000000000305:  IMAGE_REL_AMD64_REL32	__xmm@3fa555555555554b3fa555555555554b
     309:      	movapd	xmmword ptr [rbp + 0x60], xmm0
     30e:      	movapd	xmm0, xmm12
     313:      	mulpd	xmm0, xmmword ptr [rip] # 0x31b <control_dex_sin+0x31b>
		0000000000000317:  IMAGE_REL_AMD64_REL32	__xmm@bda8fa49a0861a9bbda8fa49a0861a9b
     31b:      	addpd	xmm0, xmmword ptr [rip] # 0x323 <control_dex_sin+0x323>
		000000000000031f:  IMAGE_REL_AMD64_REL32	__xmm@3e21ee9d7b4e3f053e21ee9d7b4e3f05
     323:      	movapd	xmmword ptr [rbp + 0x70], xmm0
     328:      	movapd	xmm7, xmm12
     32d:      	mulpd	xmm7, xmmword ptr [rip] # 0x335 <control_dex_sin+0x335>
		0000000000000331:  IMAGE_REL_AMD64_REL32	__xmm@be927e4f7eac4bc6be927e4f7eac4bc6
     335:      	addpd	xmm7, xmmword ptr [rip] # 0x33d <control_dex_sin+0x33d>
		0000000000000339:  IMAGE_REL_AMD64_REL32	__xmm@3efa01a019c844f53efa01a019c844f5
     33d:      	movapd	xmm0, xmmword ptr [rbx + r13]
     343:      	movapd	xmmword ptr [rbp + 0x20], xmm0
     348:      	andpd	xmm0, xmmword ptr [rip] # 0x350 <control_dex_sin+0x350>
		000000000000034c:  IMAGE_REL_AMD64_REL32	__xmm@7fffffffffffffff7fffffffffffffff
     350:      	movapd	xmm1, xmmword ptr [rip] # 0x358 <control_dex_sin+0x358>
		0000000000000354:  IMAGE_REL_AMD64_REL32	__xmm@42a2309ce540000042a2309ce5400000
     358:      	cmpnltpd	xmm1, xmm0
     35d:      	andpd	xmm1, xmm0
     361:      	movapd	xmmword ptr [rbp + 0x30], xmm1
     366:      	movapd	xmm0, xmm1
     36a:      	mulpd	xmm0, xmmword ptr [rip] # 0x372 <control_dex_sin+0x372>
		000000000000036e:  IMAGE_REL_AMD64_REL32	__xmm@3fe45f306dc9c8833fe45f306dc9c883
     372:      	movapd	xmmword ptr [rbp + 0xa0], xmm0
     37a:      	movapd	xmm10, xmm12
     37f:      	mulpd	xmm10, xmmword ptr [rip] # 0x388 <control_dex_sin+0x388>
		0000000000000384:  IMAGE_REL_AMD64_REL32	__xmm@bfe0000000000000bfe0000000000000
     388:      	addpd	xmm10, xmmword ptr [rip] # 0x391 <control_dex_sin+0x391>
		000000000000038d:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     391:      	mov	rcx, r14
     394:      	mov	rdx, r15
     397:      	call	0x39c <control_dex_sin+0x39c>
		0000000000000398:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     39c:      	movapd	xmm0, xmmword ptr [rbp + 0xb0]
     3a4:      	movapd	xmmword ptr [rbp + 0x80], xmm0
     3ac:      	movapd	xmmword ptr [rbp + 0x90], xmm0
     3b4:      	mov	rcx, r14
     3b7:      	mov	rdx, r12
     3ba:      	call	0x3bf <control_dex_sin+0x3bf>
		00000000000003bb:  IMAGE_REL_AMD64_REL32	?round@@YA?AVVec2d@@V1@@Z
     3bf:      	movapd	xmm0, xmmword ptr [rbp - 0x30]
     3c4:      	cvttsd2si	rax, xmm0
     3c9:      	unpckhpd	xmm0, xmm0              # xmm0 = xmm0[1,1]
     3cd:      	cvttsd2si	rcx, xmm0
     3d2:      	movq	xmm0, rax
     3d7:      	movq	xmm1, rcx
     3dc:      	punpcklqdq	xmm0, xmm1      # xmm0 = xmm0[0],xmm1[0]
     3e0:      	movapd	xmm1, xmm13
     3e5:      	mulpd	xmm1, xmm9
     3ea:      	mulpd	xmm9, xmm9
     3ef:      	movapd	xmm2, xmm9
     3f4:      	mulpd	xmm2, xmm9
     3f9:      	movapd	xmm4, xmmword ptr [rbp - 0x10]
     3fe:      	mulpd	xmm4, xmm2
     402:      	movapd	xmm3, xmmword ptr [rbp - 0x40]
     407:      	addpd	xmm3, xmm4
     40b:      	mulpd	xmm15, xmm9
     410:      	addpd	xmm15, xmm3
     415:      	mulpd	xmm2, xmmword ptr [rbp + 0x10]
     41a:      	movapd	xmm3, xmmword ptr [rbp - 0x20]
     41f:      	addpd	xmm3, xmm2
     423:      	mulpd	xmm6, xmm9
     428:      	addpd	xmm6, xmm3
     42c:      	mulpd	xmm15, xmm1
     431:      	addpd	xmm15, xmm13
     436:      	mulpd	xmm6, xmm9
     43b:      	movapd	xmm2, xmmword ptr [rbp]
     440:      	addpd	xmm2, xmm6
     444:      	pshufd	xmm1, xmm0, 0xa0        # xmm1 = xmm0[0,0,2,2]
     449:      	movdqa	xmm13, xmmword ptr [rip] # 0x452 <control_dex_sin+0x452>
		000000000000044e:  IMAGE_REL_AMD64_REL32	__xmm@00000001000000010000000100000001
     452:      	pand	xmm1, xmm13
     457:      	xorpd	xmm9, xmm9
     45c:      	pcmpeqd	xmm1, xmm9
     461:      	pshufd	xmm1, xmm1, 0xf5        # xmm1 = xmm1[1,1,3,3]
     466:      	pslld	xmm1, 0x1f
     46b:      	psrad	xmm1, 0x1f
     470:      	andpd	xmm15, xmm1
     475:      	andnpd	xmm1, xmm2
     479:      	orpd	xmm1, xmm15
     47e:      	psllq	xmm0, 0x3e
     483:      	pxor	xmm0, xmmword ptr [rbp - 0x60]
     488:      	movdqa	xmm15, xmmword ptr [rip] # 0x491 <control_dex_sin+0x491>
		000000000000048d:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
     491:      	pand	xmm0, xmm15
     496:      	pxor	xmm0, xmm1
     49a:      	movapd	xmm1, xmmword ptr [rbp + 0x50]
     49f:      	cvttsd2si	rax, xmm1
     4a4:      	unpckhpd	xmm1, xmm1              # xmm1 = xmm1[1,1]
     4a8:      	cvttsd2si	rcx, xmm1
     4ad:      	movq	xmm1, rax
     4b2:      	movq	xmm2, rcx
     4b7:      	punpcklqdq	xmm1, xmm2      # xmm1 = xmm1[0],xmm2[0]
     4bb:      	movapd	xmm2, xmm14
     4c0:      	mulpd	xmm2, xmm12
     4c5:      	mulpd	xmm12, xmm12
     4ca:      	movapd	xmm3, xmm12
     4cf:      	mulpd	xmm3, xmm12
     4d4:      	mulpd	xmm11, xmm3
     4d9:      	movapd	xmm4, xmmword ptr [rbp + 0x40]
     4de:      	addpd	xmm4, xmm11
     4e3:      	mulpd	xmm8, xmm12
     4e8:      	addpd	xmm8, xmm4
     4ed:      	mulpd	xmm3, xmmword ptr [rbp + 0x70]
     4f2:      	movapd	xmm4, xmmword ptr [rbp + 0x60]
     4f7:      	addpd	xmm4, xmm3
     4fb:      	mulpd	xmm7, xmm12
     500:      	addpd	xmm7, xmm4
     504:      	mulpd	xmm8, xmm2
     509:      	addpd	xmm8, xmm14
     50e:      	mulpd	xmm7, xmm12
     513:      	addpd	xmm10, xmm7
     518:      	pshufd	xmm2, xmm1, 0xa0        # xmm2 = xmm1[0,0,2,2]
     51d:      	pand	xmm2, xmm13
     522:      	pcmpeqd	xmm2, xmm9
     527:      	pshufd	xmm2, xmm2, 0xf5        # xmm2 = xmm2[1,1,3,3]
     52c:      	pslld	xmm2, 0x1f
     531:      	psrad	xmm2, 0x1f
     536:      	andpd	xmm8, xmm2
     53b:      	andnpd	xmm2, xmm10
     540:      	orpd	xmm2, xmm8
     545:      	psllq	xmm1, 0x3e
     54a:      	pxor	xmm1, xmmword ptr [rbp - 0x50]
     54f:      	pand	xmm1, xmm15
     554:      	pxor	xmm1, xmm2
     558:      	movapd	xmm2, xmmword ptr [rbp + 0xb0]
     560:      	cvttsd2si	rax, xmm2
     565:      	unpckhpd	xmm2, xmm2              # xmm2 = xmm2[1,1]
     569:      	cvttsd2si	rcx, xmm2
     56e:      	movq	xmm2, rax
     573:      	movq	xmm3, rcx
     578:      	punpcklqdq	xmm2, xmm3      # xmm2 = xmm2[0],xmm3[0]
     57c:      	movapd	xmm5, xmmword ptr [rbp + 0x80]
     584:      	movapd	xmm3, xmm5
     588:      	mulpd	xmm3, xmmword ptr [rip] # 0x590 <control_dex_sin+0x590>
		000000000000058c:  IMAGE_REL_AMD64_REL32	__xmm@bc91a62633145c07bc91a62633145c07
     590:      	movapd	xmm4, xmm5
     594:      	mulpd	xmm4, xmmword ptr [rip] # 0x59c <control_dex_sin+0x59c>
		0000000000000598:  IMAGE_REL_AMD64_REL32	__xmm@be5110b460000000be5110b460000000
     59c:      	mulpd	xmm5, xmmword ptr [rip] # 0x5a4 <control_dex_sin+0x5a4>
		00000000000005a0:  IMAGE_REL_AMD64_REL32	__xmm@bff921fb50000000bff921fb50000000
     5a4:      	movapd	xmm8, xmmword ptr [rbp + 0x30]
     5aa:      	addpd	xmm8, xmm5
     5af:      	addpd	xmm8, xmm4
     5b4:      	addpd	xmm8, xmm3
     5b9:      	movapd	xmm3, xmm8
     5be:      	mulpd	xmm3, xmm8
     5c3:      	movapd	xmm4, xmm3
     5c7:      	mulpd	xmm4, xmm3
     5cb:      	movapd	xmm5, xmm4
     5cf:      	mulpd	xmm5, xmm4
     5d3:      	movapd	xmm6, xmm3
     5d7:      	mulpd	xmm6, xmmword ptr [rip] # 0x5df <control_dex_sin+0x5df>
		00000000000005db:  IMAGE_REL_AMD64_REL32	__xmm@3f8111111110f7d03f8111111110f7d0
     5df:      	addpd	xmm6, xmmword ptr [rip] # 0x5e7 <control_dex_sin+0x5e7>
		00000000000005e3:  IMAGE_REL_AMD64_REL32	__xmm@bfc5555555555548bfc5555555555548
     5e7:      	movapd	xmm7, xmm3
     5eb:      	mulpd	xmm7, xmmword ptr [rip] # 0x5f3 <control_dex_sin+0x5f3>
		00000000000005ef:  IMAGE_REL_AMD64_REL32	__xmm@3de5d8fd1fd19ccd3de5d8fd1fd19ccd
     5f3:      	addpd	xmm7, xmmword ptr [rip] # 0x5fb <control_dex_sin+0x5fb>
		00000000000005f7:  IMAGE_REL_AMD64_REL32	__xmm@be5ae5e5a9291f5dbe5ae5e5a9291f5d
     5fb:      	mulpd	xmm7, xmm5
     5ff:      	addpd	xmm7, xmm6
     603:      	movapd	xmm6, xmm3
     607:      	mulpd	xmm6, xmmword ptr [rip] # 0x60f <control_dex_sin+0x60f>
		000000000000060b:  IMAGE_REL_AMD64_REL32	__xmm@3ec71de3567d48a13ec71de3567d48a1
     60f:      	addpd	xmm6, xmmword ptr [rip] # 0x617 <control_dex_sin+0x617>
		0000000000000613:  IMAGE_REL_AMD64_REL32	__xmm@bf2a01a019bfdf03bf2a01a019bfdf03
     617:      	mulpd	xmm6, xmm4
     61b:      	addpd	xmm6, xmm7
     61f:      	movapd	xmm7, xmm3
     623:      	mulpd	xmm7, xmmword ptr [rip] # 0x62b <control_dex_sin+0x62b>
		0000000000000627:  IMAGE_REL_AMD64_REL32	__xmm@bda8fa49a0861a9bbda8fa49a0861a9b
     62b:      	addpd	xmm7, xmmword ptr [rip] # 0x633 <control_dex_sin+0x633>
		000000000000062f:  IMAGE_REL_AMD64_REL32	__xmm@3e21ee9d7b4e3f053e21ee9d7b4e3f05
     633:      	mulpd	xmm7, xmm5
     637:      	movapd	xmm5, xmm3
     63b:      	mulpd	xmm5, xmmword ptr [rip] # 0x643 <control_dex_sin+0x643>
		000000000000063f:  IMAGE_REL_AMD64_REL32	__xmm@bf56c16c16c14f91bf56c16c16c14f91
     643:      	addpd	xmm5, xmmword ptr [rip] # 0x64b <control_dex_sin+0x64b>
		0000000000000647:  IMAGE_REL_AMD64_REL32	__xmm@3fa555555555554b3fa555555555554b
     64b:      	addpd	xmm7, xmm5
     64f:      	movapd	xmm5, xmm3
     653:      	mulpd	xmm5, xmmword ptr [rip] # 0x65b <control_dex_sin+0x65b>
		0000000000000657:  IMAGE_REL_AMD64_REL32	__xmm@be927e4f7eac4bc6be927e4f7eac4bc6
     65b:      	addpd	xmm5, xmmword ptr [rip] # 0x663 <control_dex_sin+0x663>
		000000000000065f:  IMAGE_REL_AMD64_REL32	__xmm@3efa01a019c844f53efa01a019c844f5
     663:      	mulpd	xmm5, xmm4
     667:      	addpd	xmm5, xmm7
     66b:      	movapd	xmm7, xmm8
     670:      	mulpd	xmm7, xmm3
     674:      	mulpd	xmm7, xmm6
     678:      	addpd	xmm7, xmm8
     67d:      	mulpd	xmm5, xmm4
     681:      	mulpd	xmm3, xmmword ptr [rip] # 0x689 <control_dex_sin+0x689>
		0000000000000685:  IMAGE_REL_AMD64_REL32	__xmm@bfe0000000000000bfe0000000000000
     689:      	addpd	xmm3, xmmword ptr [rip] # 0x691 <control_dex_sin+0x691>
		000000000000068d:  IMAGE_REL_AMD64_REL32	__xmm@3ff00000000000003ff0000000000000
     691:      	addpd	xmm5, xmm3
     695:      	pshufd	xmm3, xmm2, 0xa0        # xmm3 = xmm2[0,0,2,2]
     69a:      	pand	xmm3, xmm13
     69f:      	pcmpeqd	xmm3, xmm9
     6a4:      	pshufd	xmm3, xmm3, 0xf5        # xmm3 = xmm3[1,1,3,3]
     6a9:      	pslld	xmm3, 0x1f
     6ae:      	psrad	xmm3, 0x1f
     6b3:      	andpd	xmm7, xmm3
     6b7:      	andnpd	xmm3, xmm5
     6bb:      	orpd	xmm3, xmm7
     6bf:      	psllq	xmm2, 0x3e
     6c4:      	pxor	xmm2, xmmword ptr [rbp + 0x20]
     6c9:      	pand	xmm2, xmm15
     6ce:      	pxor	xmm2, xmm3
     6d2:      	movdqa	xmmword ptr [rdi + r13 - 0x20], xmm0
     6d9:      	movdqa	xmmword ptr [rdi + r13 - 0x10], xmm1
     6e0:      	movdqa	xmmword ptr [rdi + r13], xmm2
     6e6:      	add	r13, 0x30
     6ea:      	dec	rsi
     6ed:      	jne	0xb0 <control_dex_sin+0xb0>
     6f3:      	movaps	xmm6, xmmword ptr [rbp + 0xd0]
     6fa:      	movaps	xmm7, xmmword ptr [rbp + 0xe0]
     701:      	movaps	xmm8, xmmword ptr [rbp + 0xf0]
     709:      	movaps	xmm9, xmmword ptr [rbp + 0x100]
     711:      	movaps	xmm10, xmmword ptr [rbp + 0x110]
     719:      	movaps	xmm11, xmmword ptr [rbp + 0x120]
     721:      	movaps	xmm12, xmmword ptr [rbp + 0x130]
     729:      	movaps	xmm13, xmmword ptr [rbp + 0x140]
     731:      	movaps	xmm14, xmmword ptr [rbp + 0x150]
     739:      	movaps	xmm15, xmmword ptr [rbp + 0x160]
     741:      	add	rsp, 0x1f8
     748:      	pop	rbx
     749:      	pop	rdi
     74a:      	pop	rsi
     74b:      	pop	r12
     74d:      	pop	r13
     74f:      	pop	r14
     751:      	pop	r15
     753:      	pop	rbp
     754:      	ret
     755:      	nop	word ptr cs:[rax + rax]

0000000000000760 <?dtor$10@?0?control_dex_sin@4HA>:
     760:      	mov	qword ptr [rsp + 0x10], rdx
     765:      	push	rbp
     766:      	push	r15
     768:      	push	r14
     76a:      	push	r13
     76c:      	push	r12
     76e:      	push	rsi
     76f:      	push	rdi
     770:      	push	rbx
     771:      	sub	rsp, 0xc8
     778:      	lea	rbp, [rdx + 0x80]
     77f:      	movapd	xmmword ptr [rsp + 0x20], xmm15
     786:      	movapd	xmmword ptr [rsp + 0x30], xmm14
     78d:      	movapd	xmmword ptr [rsp + 0x40], xmm13
     794:      	movapd	xmmword ptr [rsp + 0x50], xmm12
     79b:      	movapd	xmmword ptr [rsp + 0x60], xmm11
     7a2:      	movapd	xmmword ptr [rsp + 0x70], xmm10
     7a9:      	movapd	xmmword ptr [rsp + 0x80], xmm9
     7b3:      	movapd	xmmword ptr [rsp + 0x90], xmm8
     7bd:      	movapd	xmmword ptr [rsp + 0xa0], xmm7
     7c6:      	movapd	xmmword ptr [rsp + 0xb0], xmm6
     7cf:      	call	0x7d4 <?dtor$10@?0?control_dex_sin@4HA+0x74>
		00000000000007d0:  IMAGE_REL_AMD64_REL32	__std_terminate
     7d4:      	int3

Disassembly of section .text:

0000000000000000 <control_mag_sin>:
       0:      	push	r14
       2:      	push	rsi
       3:      	push	rdi
       4:      	push	rbx
       5:      	sub	rsp, 0x48
       9:      	movaps	xmmword ptr [rsp + 0x30], xmm7
       e:      	movaps	xmmword ptr [rsp + 0x20], xmm6
      13:      	test	r8, r8
      16:      	je	0xb9 <control_mag_sin+0xb9>
      1c:      	mov	rsi, r8
      1f:      	mov	rdi, rdx
      22:      	mov	rbx, rcx
      25:      	mov	r14d, 0x28
      2b:      	nop	dword ptr [rax + rax]
      30:      	movsd	xmm0, qword ptr [rbx + r14 - 0x28]
      37:      	call	0x3c <control_mag_sin+0x3c>
		0000000000000038:  IMAGE_REL_AMD64_REL32	sin
      3c:      	movaps	xmm6, xmm0
      3f:      	movsd	xmm0, qword ptr [rbx + r14 - 0x20]
      46:      	call	0x4b <control_mag_sin+0x4b>
		0000000000000047:  IMAGE_REL_AMD64_REL32	sin
      4b:      	movaps	xmm7, xmm0
      4e:      	movsd	xmm0, qword ptr [rbx + r14 - 0x18]
      55:      	call	0x5a <control_mag_sin+0x5a>
		0000000000000056:  IMAGE_REL_AMD64_REL32	sin
      5a:      	movsd	qword ptr [rdi + r14 - 0x28], xmm6
      61:      	movsd	qword ptr [rdi + r14 - 0x20], xmm7
      68:      	movsd	qword ptr [rdi + r14 - 0x18], xmm0
      6f:      	movsd	xmm0, qword ptr [rbx + r14 - 0x10]
      76:      	call	0x7b <control_mag_sin+0x7b>
		0000000000000077:  IMAGE_REL_AMD64_REL32	sin
      7b:      	movaps	xmm6, xmm0
      7e:      	movsd	xmm0, qword ptr [rbx + r14 - 0x8]
      85:      	call	0x8a <control_mag_sin+0x8a>
		0000000000000086:  IMAGE_REL_AMD64_REL32	sin
      8a:      	movaps	xmm7, xmm0
      8d:      	movsd	xmm0, qword ptr [rbx + r14]
      93:      	call	0x98 <control_mag_sin+0x98>
		0000000000000094:  IMAGE_REL_AMD64_REL32	sin
      98:      	movsd	qword ptr [rdi + r14 - 0x10], xmm6
      9f:      	movsd	qword ptr [rdi + r14 - 0x8], xmm7
      a6:      	movsd	qword ptr [rdi + r14], xmm0
      ac:      	add	r14, 0x30
      b0:      	dec	rsi
      b3:      	jne	0x30 <control_mag_sin+0x30>
      b9:      	movaps	xmm6, xmmword ptr [rsp + 0x20]
      be:      	movaps	xmm7, xmmword ptr [rsp + 0x30]
      c3:      	add	rsp, 0x48
      c7:      	pop	rbx
      c8:      	pop	rdi
      c9:      	pop	rsi
      ca:      	pop	r14
      cc:      	ret

Disassembly of section .text:

0000000000000000 <?round@@YA?AVVec2d@@V1@@Z>:
       0:      	push	rsi
       1:      	push	rdi
       2:      	sub	rsp, 0x158
       9:      	movaps	xmmword ptr [rsp + 0x140], xmm6
      11:      	mov	rdi, rdx
      14:      	mov	rsi, rcx
      17:      	mov	rax, qword ptr [rip]    # 0x1e <?round@@YA?AVVec2d@@V1@@Z+0x1e>
		000000000000001a:  IMAGE_REL_AMD64_REL32	__security_cookie
      1e:      	xor	rax, rsp
      21:      	mov	qword ptr [rsp + 0x138], rax
      29:      	mov	qword ptr [rsp + 0xa8], rsi
      31:      	mov	qword ptr [rsp + 0xa0], rdi
      39:      	call	0x3e <?round@@YA?AVVec2d@@V1@@Z+0x3e>
		000000000000003a:  IMAGE_REL_AMD64_REL32	??$constant4ui@$0A@$0IAAAAAAA@$0A@$0IAAAAAAA@@@YA?AT__m128i@@XZ
      3e:      	movapd	xmmword ptr [rsp + 0x20], xmm0
      44:      	lea	rcx, [rsp + 0x120]
      4c:      	lea	rdx, [rsp + 0x20]
      51:      	call	0x56 <?round@@YA?AVVec2d@@V1@@Z+0x56>
		0000000000000052:  IMAGE_REL_AMD64_REL32	??0Vec2d@@QEAA@U__m128d@@@Z
      56:      	call	0x5b <?round@@YA?AVVec2d@@V1@@Z+0x5b>
		0000000000000057:  IMAGE_REL_AMD64_REL32	??$constant4ui@$0A@$0EDDAAAAA@$0A@$0EDDAAAAA@@@YA?AT__m128i@@XZ
      5b:      	movapd	xmmword ptr [rsp + 0x30], xmm0
      61:      	lea	rcx, [rsp + 0x110]
      69:      	lea	rdx, [rsp + 0x30]
      6e:      	call	0x73 <?round@@YA?AVVec2d@@V1@@Z+0x73>
		000000000000006f:  IMAGE_REL_AMD64_REL32	??0Vec2d@@QEAA@U__m128d@@@Z
      73:      	lea	rcx, [rsp + 0x120]
      7b:      	call	0x80 <?round@@YA?AVVec2d@@V1@@Z+0x80>
		000000000000007c:  IMAGE_REL_AMD64_REL32	??BVec2d@@QEBA?AU__m128d@@XZ
      80:      	movaps	xmm6, xmm0
      83:      	mov	rcx, rdi
      86:      	call	0x8b <?round@@YA?AVVec2d@@V1@@Z+0x8b>
		0000000000000087:  IMAGE_REL_AMD64_REL32	??BVec2d@@QEBA?AU__m128d@@XZ
      8b:      	pand	xmm0, xmm6
      8f:      	movapd	xmmword ptr [rsp + 0x40], xmm0
      95:      	lea	rcx, [rsp + 0x100]
      9d:      	lea	rdx, [rsp + 0x40]
      a2:      	call	0xa7 <?round@@YA?AVVec2d@@V1@@Z+0xa7>
		00000000000000a3:  IMAGE_REL_AMD64_REL32	??0Vec2d@@QEAA@U__m128d@@@Z
      a7:      	lea	rcx, [rsp + 0x100]
      af:      	call	0xb4 <?round@@YA?AVVec2d@@V1@@Z+0xb4>
		00000000000000b0:  IMAGE_REL_AMD64_REL32	??BVec2d@@QEBA?AU__m128d@@XZ
      b4:      	movaps	xmm6, xmm0
      b7:      	lea	rcx, [rsp + 0x110]
      bf:      	call	0xc4 <?round@@YA?AVVec2d@@V1@@Z+0xc4>
		00000000000000c0:  IMAGE_REL_AMD64_REL32	??BVec2d@@QEBA?AU__m128d@@XZ
      c4:      	por	xmm0, xmm6
      c8:      	movapd	xmmword ptr [rsp + 0x50], xmm0
      ce:      	lea	rcx, [rsp + 0xf0]
      d6:      	lea	rdx, [rsp + 0x50]
      db:      	call	0xe0 <?round@@YA?AVVec2d@@V1@@Z+0xe0>
		00000000000000dc:  IMAGE_REL_AMD64_REL32	??0Vec2d@@QEAA@U__m128d@@@Z
      e0:      	mov	rax, qword ptr [rsp + 0xf0]
      e8:      	mov	qword ptr [rsp + 0xe0], rax
      f0:      	mov	rax, qword ptr [rsp + 0xf8]
      f8:      	mov	qword ptr [rsp + 0xe8], rax
     100:      	mov	rax, qword ptr [rsp + 0xf0]
     108:      	mov	qword ptr [rsp + 0xc0], rax
     110:      	mov	rax, qword ptr [rsp + 0xf8]
     118:      	mov	qword ptr [rsp + 0xc8], rax
     120:      	mov	rax, qword ptr [rdi]
     123:      	mov	qword ptr [rsp + 0xb0], rax
     12b:      	mov	rax, qword ptr [rdi + 0x8]
     12f:      	mov	qword ptr [rsp + 0xb8], rax
     137:      	movapd	xmm0, xmmword ptr [rsp + 0xb0]
     140:      	movapd	xmm1, xmmword ptr [rsp + 0xc0]
     149:      	movapd	xmmword ptr [rsp + 0x70], xmm0
     14f:      	movapd	xmmword ptr [rsp + 0x60], xmm1
     155:      	lea	rcx, [rsp + 0xd0]
     15d:      	lea	rdx, [rsp + 0x70]
     162:      	lea	r8, [rsp + 0x60]
     167:      	call	0x16c <?round@@YA?AVVec2d@@V1@@Z+0x16c>
		0000000000000168:  IMAGE_REL_AMD64_REL32	??H@YA?AVVec2d@@V0@0@Z
     16c:      	movapd	xmm0, xmmword ptr [rsp + 0xd0]
     175:      	movapd	xmm1, xmmword ptr [rsp + 0xe0]
     17e:      	movapd	xmmword ptr [rsp + 0x90], xmm0
     187:      	movapd	xmmword ptr [rsp + 0x80], xmm1
     190:      	lea	rdx, [rsp + 0x90]
     198:      	lea	r8, [rsp + 0x80]
     1a0:      	mov	rcx, rsi
     1a3:      	call	0x1a8 <?round@@YA?AVVec2d@@V1@@Z+0x1a8>
		00000000000001a4:  IMAGE_REL_AMD64_REL32	??G@YA?AVVec2d@@V0@0@Z
     1a8:      	mov	rcx, qword ptr [rsp + 0x138]
     1b0:      	xor	rcx, rsp
     1b3:      	cmp	rcx, qword ptr [rip]    # 0x1ba <?round@@YA?AVVec2d@@V1@@Z+0x1ba>
		00000000000001b6:  IMAGE_REL_AMD64_REL32	__security_cookie
     1ba:      	jne	0x1d0 <?round@@YA?AVVec2d@@V1@@Z+0x1d0>
     1bc:      	jmp	0x1be <?round@@YA?AVVec2d@@V1@@Z+0x1be>
     1be:      	movaps	xmm6, xmmword ptr [rsp + 0x140]
     1c6:      	add	rsp, 0x158
     1cd:      	pop	rdi
     1ce:      	pop	rsi
     1cf:      	ret
     1d0:      	call	0x1d5 <?round@@YA?AVVec2d@@V1@@Z+0x1d5>
		00000000000001d1:  IMAGE_REL_AMD64_REL32	__security_check_cookie
     1d5:      	int3

Disassembly of section .text:

0000000000000000 <??G@YA?AVVec2d@@V0@0@Z>:
       0:      	movapd	xmm0, xmmword ptr [rdx]
       4:      	subpd	xmm0, xmmword ptr [r8]
       9:      	movapd	xmmword ptr [rcx], xmm0
       d:      	ret

Disassembly of section .text:

0000000000000000 <??BVec2d@@QEBA?AU__m128d@@XZ>:
       0:      	movaps	xmm0, xmmword ptr [rcx]
       3:      	ret

Disassembly of section .text:

0000000000000000 <??0Vec2d@@QEAA@U__m128d@@@Z>:
       0:      	mov	rax, rcx
       3:      	movaps	xmm0, xmmword ptr [rdx]
       6:      	movaps	xmmword ptr [rcx], xmm0
       9:      	ret

Disassembly of section .text:

0000000000000000 <??$constant4ui@$0A@$0IAAAAAAA@$0A@$0IAAAAAAA@@@YA?AT__m128i@@XZ>:
       0:      	movaps	xmm0, xmmword ptr [rip] # 0x7 <??$constant4ui@$0A@$0IAAAAAAA@$0A@$0IAAAAAAA@@@YA?AT__m128i@@XZ+0x7>
		0000000000000003:  IMAGE_REL_AMD64_REL32	__xmm@80000000000000008000000000000000
       7:      	ret

Disassembly of section .text:

0000000000000000 <??$constant4ui@$0A@$0EDDAAAAA@$0A@$0EDDAAAAA@@@YA?AT__m128i@@XZ>:
       0:      	movaps	xmm0, xmmword ptr [rip] # 0x7 <??$constant4ui@$0A@$0EDDAAAAA@$0A@$0EDDAAAAA@@@YA?AT__m128i@@XZ+0x7>
		0000000000000003:  IMAGE_REL_AMD64_REL32	__xmm@43300000000000004330000000000000
       7:      	ret

Disassembly of section .text:

0000000000000000 <??H@YA?AVVec2d@@V0@0@Z>:
       0:      	movapd	xmm0, xmmword ptr [rdx]
       4:      	addpd	xmm0, xmmword ptr [r8]
       9:      	movapd	xmmword ptr [rcx], xmm0
       d:      	ret
