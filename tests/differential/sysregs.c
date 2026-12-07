// Differential fixture: user-mode A64 system-register instructions.
// Every instruction here is executable at EL0 under qemu-aarch64, so the
// reference and Phoenix must print the same four words.
#include <stdio.h>

int main(void) {
    unsigned long long old, tpidr, ro, ctr, dczid;
    __asm__ volatile("mrs %0, tpidr_el0" : "=r"(old));

    unsigned long long value = 0x1234;
    __asm__ volatile("msr tpidr_el0, %0" : "+r"(value));
    __asm__ volatile("mrs %0, tpidr_el0" : "=r"(tpidr));
    __asm__ volatile("mrs %0, tpidrro_el0" : "=r"(ro));

    // Restore before any libc call: TPIDR_EL0 is the guest's TLS pointer.
    __asm__ volatile("msr tpidr_el0, %0" : "+r"(old));

    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    __asm__ volatile("mrs %0, dczid_el0" : "=r"(dczid));

    printf("tpidr=%llx ro=%llx ctr=%llx dczid=%llx\n", tpidr, ro, ctr, dczid);
    return 0;
}
