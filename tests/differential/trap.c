// Differential fixture: HotSpot's NativeDeoptInstruction trap.
// DCPS1 is undefined at EL0 and must raise SIGILL with the ucontext PC on the
// trap instruction. The JVM's SIGILL handler reads the word at that PC and
// redirects to the nmethod's deopt handler; Phoenix must produce the same
// frame instead of terminating the thread.
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <ucontext.h>

static volatile int handled;
static volatile int signo_seen;
static volatile unsigned long fault_pc;
static volatile uint32_t fault_word;
static void *insn_addr;

static void handler(int sig, siginfo_t *si, void *ucv) {
    ucontext_t *uc = (ucontext_t *)ucv;
    (void)si;
    signo_seen = sig;
    fault_pc = (unsigned long)uc->uc_mcontext.pc;
    fault_word = *(uint32_t *)fault_pc;
    handled = 1;
    uc->uc_mcontext.pc += 4;
}

int main(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGILL, &sa, 0);

    __asm__ volatile(
        "adr %0, .Linsn_%=\n"
        ".Linsn_%=:\n"
        ".inst 0xd4ade001\n"
        : "=r"(insn_addr));

    printf("handled=%d sig=%d pc_ok=%d word=%08x\n",
           handled, signo_seen,
           fault_pc == (unsigned long)insn_addr,
           (unsigned)fault_word);
    return 0;
}
