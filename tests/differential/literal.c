// Differential fixture: PC-relative LDR (literal), both GPR and FP/SIMD.
// C2 materializes float constants as `ldr sN, [pc, #-…]`; HotSpot stubs use
// the word/dword forms. All variants must read the same bytes qemu reads.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct out {
    uint32_t s;
    uint64_t d;
    uint8_t q[16];
    uint32_t w;
    uint64_t x;
    int64_t sw;
};

__asm__(
    ".text\n"
    ".globl literal_probe\n"
    ".type literal_probe, %function\n"
    "literal_probe:\n"
    "  ldr s1, .Lc_s\n"
    "  ldr d2, .Lc_d\n"
    "  ldr q3, .Lc_q\n"
    "  ldr w4, .Lc_w\n"
    "  ldr x5, .Lc_x\n"
    "  ldrsw x6, .Lc_s32\n"
    "  str s1, [x0]\n"
    "  str d2, [x0, #8]\n"
    "  str q3, [x0, #16]\n"
    "  str w4, [x0, #32]\n"
    "  str x5, [x0, #40]\n"
    "  str x6, [x0, #48]\n"
    "  ret\n"
    ".p2align 4\n"
    ".Lc_s:   .word 0x3fa00000\n"
    ".p2align 3\n"
    ".Lc_d:   .xword 0x400c000000000000\n"
    ".p2align 4\n"
    ".Lc_q:   .xword 0x0123456789abcdef\n"
    "         .xword 0xfedcba9876543210\n"
    ".Lc_w:   .word 0xfffffffe\n"
    ".p2align 3\n"
    ".Lc_x:   .xword 0x1122334455667788\n"
    ".Lc_s32: .word 0xfedcba98\n"
    ".size literal_probe, .-literal_probe\n"
);

extern void literal_probe(struct out *o);

static uint64_t le64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) {
        v = (v << 8) | p[i];
    }
    return v;
}

int main(void) {
    struct out o;
    memset(&o, 0, sizeof o);
    literal_probe(&o);
    printf("s=%08x d=%016llx q0=%016llx q1=%016llx w=%08x x=%016llx sw=%016llx\n",
           o.s,
           (unsigned long long)o.d,
           (unsigned long long)le64(o.q),
           (unsigned long long)le64(o.q + 8),
           o.w,
           (unsigned long long)o.x,
           (unsigned long long)o.sw);
    return 0;
}
