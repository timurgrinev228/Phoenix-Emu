// Differential fixture: a folded MOVZ/MOVK constant stays materialized when
// a conditional branch leaves the optimized prefix, and the successor block
// faults while using the register.  Mirrors C2 emitting a static-final oop
// as MOVZ/MOVK, then LDR/CMP/B.NE to the inflated-monitor unlock path.
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <ucontext.h>
#include <unistd.h>

static uint64_t data[4] = {8, 0, 0, 0};
static char out[64];
static unsigned long outlen;

static void hex(uint64_t v) {
    char *p = out;
    for (int i = 15; i >= 0; i--) {
        unsigned d = (v >> (i * 4)) & 15;
        *p++ = d < 10 ? '0' + d : 'a' + d - 10;
    }
    *p++ = '\n';
    outlen = p - out;
}

static void handler(int signo, siginfo_t *info, void *context) {
    (void)signo;
    (void)info;
    ucontext_t *uc = (ucontext_t *)context;
    hex(uc->uc_mcontext.regs[13]);
    write(1, out, outlen);
    uc->uc_mcontext.pc += 4;
}

int main(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0);
    uint64_t *d = data;
    uint64_t value;
    __asm__ volatile(
        "movz x13, #0xbeef\n"
        "movk x13, #0xdead, lsl #16\n"
        "movz x13, #0xe7b8\n"
        "movk x13, #0x850e, lsl #16\n"
        "movk x13, #0, lsl #32\n"
        "ldr w12, [%1]\n"
        "sub w12, w12, #8\n"
        "ldr x11, [%1, x12]\n"
        "cmp x13, x11\n"
        "b.ne 1f\n"
        "mov %0, #1\n"
        "b 2f\n"
        "1:\n"
        "ldr x12, [x13, #0x88]\n"
        "mov %0, x12\n"
        "2:\n"
        : "=r"(value) : "r"(d) : "x11", "x12", "x13", "memory");
    (void)value;
    return 0;
}
