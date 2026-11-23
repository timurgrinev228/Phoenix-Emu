//! Declarative thunk specifications and the [`thunks!`](crate::thunks) macro.
//!
//! A [`ThunkSpec`] is a `const`-constructible description of one host function
//! (or one reverse-callback entry point). It is deliberately small and `Copy`
//! so that a whole interface can live in a `static` table with no allocation.

/// ABI classification of one argument or return value.
///
/// The two ABIs we bridge are AAPCS64 (guest, AArch64) and System V AMD64
/// (host, x86-64). This enum is the *common* vocabulary used to decide where a
/// value lives in each ABI; see [`crate::abi`] for the actual placement map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AbiType {
    Void = 0,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    /// A 64-bit guest/host pointer. Treated as an INTEGER-class value in both ABIs.
    Ptr,
    /// IEEE-754 single precision (SSE / `v` register).
    F32,
    /// IEEE-754 double precision (SSE / `v` register).
    F64,
    /// Small C struct passed/returned by value, at most 16 bytes.
    ///
    /// `float_aggregate` marks an Homogeneous Aggregate (all members `F32`/`F64`):
    /// those use `v0..vN` / `xmm0..xmmN` instead of integer registers.
    Struct { size: u8, float_aggregate: bool },
}

impl AbiType {
    pub const fn is_void(self) -> bool {
        matches!(self, Self::Void)
    }
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
    pub const fn is_float_aggregate(self) -> bool {
        matches!(self, Self::Struct { float_aggregate: true, .. })
    }
    /// True when the value travels in an SSE/`v` register rather than a GPR.
    pub const fn is_fp_class(self) -> bool {
        self.is_float() || self.is_float_aggregate()
    }
    pub const fn size_bytes(self) -> u8 {
        match self {
            Self::Void => 0,
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::Ptr | Self::F64 => 8,
            Self::Struct { size, .. } => size,
        }
    }
    /// Number of INTEGER registers needed (1, 2 for a 9..16 byte struct, 0 for FP).
    pub const fn gpr_slots(self) -> u8 {
        if self.is_fp_class() {
            0
        } else if self.size_bytes() > 8 {
            2
        } else {
            1
        }
    }
    /// Const helper for struct types (usable inside `thunks!`).
    pub const fn s(size: u8, float_aggregate: bool) -> Self {
        Self::Struct { size, float_aggregate }
    }
}

/// One host-callable function or one guest reverse-callback entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThunkSpec {
    /// Name as seen by the guest (import symbol / callback typedef name).
    pub name: &'static str,
    /// Ordered argument types.
    pub args: &'static [AbiType],
    /// Return type.
    pub ret: AbiType,
    /// `true` for a host-callable reverse callback (SysV -> AAPCS64 direction).
    pub callback: bool,
    /// Native library that exports `name`; `None` for loader/libc builtins.
    pub host_lib: Option<&'static str>,
}

impl ThunkSpec {
    pub const fn new(
        name: &'static str,
        args: &'static [AbiType],
        ret: AbiType,
        host_lib: Option<&'static str>,
    ) -> Self {
        Self { name, args, ret, callback: false, host_lib }
    }

    pub const fn as_callback(
        name: &'static str,
        args: &'static [AbiType],
        ret: AbiType,
        host_lib: Option<&'static str>,
    ) -> Self {
        Self { name, args, ret, callback: true, host_lib }
    }
}

/// Internal helper for [`thunks!`]: detect the `[callback]` marker.
#[doc(hidden)]
#[macro_export]
macro_rules! __has_callback {
    () => { false };
    (callback) => { true };
}

/// Declare a table of [`ThunkSpec`]s concisely.
///
/// Syntax:
/// ```ignore
/// thunks! {
///     "libvulkan.so.1" => {
///         "vkCreateInstance" (AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
///         "vkAllocationFunction" [callback]
///             (AbiType::Ptr, AbiType::U64, AbiType::U64, AbiType::I32) -> AbiType::Ptr;
///     },
/// }
/// ```
///
/// Expands to an array expression `[ThunkSpec; N]`, so it can be used as
/// `pub static T: &[ThunkSpec] = &thunks! { ... };`.
#[macro_export]
macro_rules! thunks {
    ( $( $lib:literal => {
        $( $name:literal $( [ $cb:ident ] )? ( $( $arg:expr ),* $(,)? ) -> $ret:expr ; )*
    } ),* $(,)? ) => {
        [ $( $(
            $crate::ThunkSpec {
                name: $name,
                args: &[ $( $arg ),* ],
                ret: $ret,
                callback: $crate::__has_callback!( $( $cb )? ),
                host_lib: Some( $lib ),
            }
        ),* ),* ]
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_type_helpers() {
        assert_eq!(AbiType::U32.size_bytes(), 4);
        assert_eq!(AbiType::Ptr.gpr_slots(), 1);
        assert_eq!(AbiType::s(16, false).gpr_slots(), 2);
        assert_eq!(AbiType::s(8, true).gpr_slots(), 0);
        assert!(AbiType::F64.is_fp_class());
        assert!(!AbiType::I64.is_fp_class());
    }

    #[test]
    fn macro_builds_static_table() {
        static T: &[ThunkSpec] = &thunks! {
            "libvulkan.so.1" => {
                "vkCreateInstance" (AbiType::Ptr, AbiType::Ptr) -> AbiType::I32;
                "vkAllocationFunction" [callback]
                    (AbiType::Ptr, AbiType::U64) -> AbiType::Ptr;
            },
        };
        assert_eq!(T.len(), 2);
        assert!(!T[0].callback);
        assert!(T[1].callback);
        assert_eq!(T[1].args.len(), 2);
        assert_eq!(T[0].host_lib, Some("libvulkan.so.1"));
    }
}
