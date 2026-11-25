//! Fingerprint the vendored translator sources so cached native code is bound
//! to them: every non-test source, and the locked version of `rustc_apfloat`,
//! whose code computes emitted floating-point values.
fn main() {
    phoenix_emu_translator_fingerprint::emit_with(
        "PHOENIX_COMPILER_SOURCE_SHA256",
        &["Cargo.toml", "build.rs", "src"],
        &phoenix_emu_translator_fingerprint::Options {
            skip_test_modules: true,
            locked: &[("../../Cargo.lock", &["rustc_apfloat"])],
        },
    );
}
