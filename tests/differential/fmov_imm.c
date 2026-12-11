// Differential fixture: scalar FMOV immediate encoding, including imm8
// values whose low three bits are nonzero (the mask used to reject them).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    float f_neg = 0, f_pos = 0;
    double d_neg = 0, d_one = 0;
    uint64_t fa = (uint64_t)&f_neg, fb = (uint64_t)&f_pos;
    uint64_t dc = (uint64_t)&d_neg, dd = (uint64_t)&d_one;
    __asm__ volatile(
        "fmov s0, #-5.5\n"
        "str s0, [%0]\n"
        "fmov s1, #5.5\n"
        "str s1, [%1]\n"
        "fmov d0, #-5.5\n"
        "str d0, [%2]\n"
        "fmov d1, #1.0\n"
        "str d1, [%3]\n"
        :
        : "r"(fa), "r"(fb), "r"(dc), "r"(dd)
        : "s0", "s1", "d0", "d1", "memory");

    uint32_t ua, ub;
    uint64_t uc, ud;
    memcpy(&ua, &f_neg, 4);
    memcpy(&ub, &f_pos, 4);
    memcpy(&uc, &d_neg, 8);
    memcpy(&ud, &d_one, 8);
    printf("sneg=%08x spos=%08x dneg=%016llx done=%016llx\n",
           ua, ub, (unsigned long long)uc, (unsigned long long)ud);
    return 0;
}
