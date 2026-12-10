// Differential fixture: rt_sigreturn restores the NEON register file.
// A signal handler is ordinary guest code and may clobber V0-V31; a real
// kernel saves the whole fpsimd_context when it delivers the signal and
// restores every vector register when the handler returns. Phoenix used to
// restore only FPSR/FPCR, so the interrupted code resumed with the handler's
// vectors (and a safepoint poll inside a vectorized Java loop then corrupted
// its live values).
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>

typedef struct {
    uint64_t word[2];
} Vector;

static Vector before[32];
static Vector after[32];
static void *fault_page;

// Every register gets a distinct 128-bit pattern.
static void set_vectors(void) {
    __asm__ volatile(
        "movi v0.16b, #0x10\n"
        "movi v1.16b, #0x11\n"
        "movi v2.16b, #0x12\n"
        "movi v3.16b, #0x13\n"
        "movi v4.16b, #0x14\n"
        "movi v5.16b, #0x15\n"
        "movi v6.16b, #0x16\n"
        "movi v7.16b, #0x17\n"
        "movi v8.16b, #0x18\n"
        "movi v9.16b, #0x19\n"
        "movi v10.16b, #0x1a\n"
        "movi v11.16b, #0x1b\n"
        "movi v12.16b, #0x1c\n"
        "movi v13.16b, #0x1d\n"
        "movi v14.16b, #0x1e\n"
        "movi v15.16b, #0x1f\n"
        "movi v16.16b, #0x20\n"
        "movi v17.16b, #0x21\n"
        "movi v18.16b, #0x22\n"
        "movi v19.16b, #0x23\n"
        "movi v20.16b, #0x24\n"
        "movi v21.16b, #0x25\n"
        "movi v22.16b, #0x26\n"
        "movi v23.16b, #0x27\n"
        "movi v24.16b, #0x28\n"
        "movi v25.16b, #0x29\n"
        "movi v26.16b, #0x2a\n"
        "movi v27.16b, #0x2b\n"
        "movi v28.16b, #0x2c\n"
        "movi v29.16b, #0x2d\n"
        "movi v30.16b, #0x2e\n"
        "movi v31.16b, #0x2f\n"
        ::: "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
            "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
            "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
            "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
            "memory");
}

static void capture(Vector *out) {
    __asm__ volatile(
        "stp q0, q1, [%0, #0]\n"
        "stp q2, q3, [%0, #32]\n"
        "stp q4, q5, [%0, #64]\n"
        "stp q6, q7, [%0, #96]\n"
        "stp q8, q9, [%0, #128]\n"
        "stp q10, q11, [%0, #160]\n"
        "stp q12, q13, [%0, #192]\n"
        "stp q14, q15, [%0, #224]\n"
        "stp q16, q17, [%0, #256]\n"
        "stp q18, q19, [%0, #288]\n"
        "stp q20, q21, [%0, #320]\n"
        "stp q22, q23, [%0, #352]\n"
        "stp q24, q25, [%0, #384]\n"
        "stp q26, q27, [%0, #416]\n"
        "stp q28, q29, [%0, #448]\n"
        "stp q30, q31, [%0, #480]\n"
        :: "r"(out) : "memory");
}

// The handler clobbers the caller-saved bank. The kernel must put the
// interrupted values back on sigreturn even though the handler overwrote them.
__attribute__((noinline)) static void clobber_vectors(void) {
    __asm__ volatile(
        "movi v0.16b, #0x80\n"
        "movi v1.16b, #0x81\n"
        "movi v2.16b, #0x82\n"
        "movi v3.16b, #0x83\n"
        "movi v4.16b, #0x84\n"
        "movi v5.16b, #0x85\n"
        "movi v6.16b, #0x86\n"
        "movi v7.16b, #0x87\n"
        "movi v8.16b, #0x88\n"
        "movi v9.16b, #0x89\n"
        "movi v10.16b, #0x8a\n"
        "movi v11.16b, #0x8b\n"
        "movi v12.16b, #0x8c\n"
        "movi v13.16b, #0x8d\n"
        "movi v14.16b, #0x8e\n"
        "movi v15.16b, #0x8f\n"
        "movi v16.16b, #0x90\n"
        "movi v17.16b, #0x91\n"
        "movi v18.16b, #0x92\n"
        "movi v19.16b, #0x93\n"
        "movi v20.16b, #0x94\n"
        "movi v21.16b, #0x95\n"
        "movi v22.16b, #0x96\n"
        "movi v23.16b, #0x97\n"
        "movi v24.16b, #0x98\n"
        "movi v25.16b, #0x99\n"
        "movi v26.16b, #0x9a\n"
        "movi v27.16b, #0x9b\n"
        "movi v28.16b, #0x9c\n"
        "movi v29.16b, #0x9d\n"
        "movi v30.16b, #0x9e\n"
        "movi v31.16b, #0x9f\n"
        ::: "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
            "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
            "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
            "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
            "memory");
}

static void handler(int signo, siginfo_t *info, void *context) {
    (void)signo;
    (void)info;
    // Skip the faulting load so the interrupted code can continue.
    ((ucontext_t *)context)->uc_mcontext.pc += 4;
    clobber_vectors();
}

int main(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGSEGV, &sa, 0) != 0) {
        printf("sigaction failed\n");
        return 1;
    }
    fault_page = mmap(0, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (fault_page == MAP_FAILED) {
        printf("mmap failed\n");
        return 1;
    }

    set_vectors();
    capture(before);
    volatile int sink = *(volatile int *)fault_page;
    (void)sink;
    capture(after);

    int mismatch = -1;
    for (int i = 0; i < 32; i++) {
        if (before[i].word[0] != after[i].word[0] ||
            before[i].word[1] != after[i].word[1]) {
            mismatch = i;
            break;
        }
    }
    if (mismatch < 0) {
        printf("ok\n");
    } else {
        printf("mismatch v%d before=%016llx%016llx after=%016llx%016llx\n",
               mismatch,
               (unsigned long long)before[mismatch].word[1],
               (unsigned long long)before[mismatch].word[0],
               (unsigned long long)after[mismatch].word[1],
               (unsigned long long)after[mismatch].word[0]);
    }
    return 0;
}
