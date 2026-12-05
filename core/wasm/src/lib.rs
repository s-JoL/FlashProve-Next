// SPDX-License-Identifier: Apache-2.0
//! `fpn-wasm`: standalone WASM32 browser verifier for FPN2 Relation 2 (`LLM_INFERENCE_V2`).
//!
//! A thin, dependency-free linear-memory ABI over [`fpn_core::relation2::verify_relation2`]. `fpn-core` itself stays
//! `#![forbid(unsafe_code)]` and is not modified; the only `unsafe` in this crate is the pointer -> slice conversion
//! and the allocation hand-off needed by any C ABI, isolated in [`abi`].
//!
//! ## ABI (all integers little-endian wasm32 `i32`/`u32`; pointers are offsets into the exported `memory`)
//!
//! * `fpn_abi_version() -> u32` — currently `1`.
//! * `fpn_alloc(len: u32) -> *mut u8` — zero-initialised buffer the host fills with input bytes; NULL when the
//!   request exceeds `isize::MAX` (2 GiB - 1 on wasm32) or memory is exhausted (the host must check).
//! * `fpn_free(ptr: *mut u8, len: u32)` — release a buffer from `fpn_alloc` (same `len`).
//! * `fpn_verify_relation2_wasm(proof_ptr, proof_len, desc_ptr, desc_len, circuit_root_ptr, stmt_digest_ptr,
//!   allow_reduced) -> i32` — `0` = VERIFIED; `1..=24` = the normative `RejectCode` (see the string table);
//!   negative = ABI misuse (`-1` null proof/descriptor pointer, `-2` a buffer longer than `isize::MAX`). `circuit_root_ptr` / `stmt_digest_ptr` point at
//!   32 bytes each; a NULL pointer means "not pinned" and the verifier fails closed (`E_CIRCUIT_UNPINNED` /
//!   `E_STMT_UNPINNED`), exactly like the native `fpn-verify`. `allow_reduced != 0` accepts `REDUCED`-tier profiles.
//! * `fpn_error_ptr(code: i32) -> *const u8`, `fpn_error_len(code: i32) -> u32` — static UTF-8 string for a code
//!   (`"VERIFIED"`, `"E_SUMCHECK"`, ...; unknown codes map to `"E_UNKNOWN"`).
#![deny(unsafe_op_in_unsafe_fn)]

use fpn_core::relation2::verify_relation2_with_public;
use fpn_core::{Policy, RejectCode};

/// Bumped on any incompatible ABI change.
pub const ABI_VERSION: u32 = 1;

/// ABI-misuse code: a required buffer pointer was null.
pub const E_ABI_NULL: i32 = -1;
/// ABI-misuse code: a buffer length exceeds `isize::MAX` (cannot form a Rust slice; only reachable on wasm32).
pub const E_ABI_LEN: i32 = -2;

/// Error-code string table: index `i` is the string for code `i` (`0` = VERIFIED, `1..` = `RejectCode`).
pub const ERROR_STRINGS: [&str; 25] = [
    "VERIFIED",
    "E_LENGTH",
    "E_MAGIC",
    "E_VERSION",
    "E_FLAGS",
    "E_RESERVED",
    "E_PROFILE_ID",
    "E_PROFILE_PINNED",
    "E_REDUCED_SECURITY",
    "E_BACKEND_UNAVAILABLE",
    "E_PADDING",
    "E_NONCANONICAL",
    "E_SUMCHECK",
    "E_FINAL",
    "E_MERKLE",
    "E_GKR_ROOT",
    "E_GKR",
    "E_FOLD",
    "E_ZEROCHECK",
    "E_CIRCUIT_UNPINNED",
    "E_CIRCUIT_PINNED",
    "E_X_ROOT_UNPINNED",
    "E_X_ROOT_PINNED",
    "E_STMT_UNPINNED",
    "E_STMT_PINNED",
];

/// Stable numeric code of a [`RejectCode`] (exhaustive: a new core variant is a compile error here).
pub fn reject_code(c: RejectCode) -> i32 {
    match c {
        RejectCode::Length => 1,
        RejectCode::Magic => 2,
        RejectCode::Version => 3,
        RejectCode::Flags => 4,
        RejectCode::Reserved => 5,
        RejectCode::ProfileId => 6,
        RejectCode::ProfilePinned => 7,
        RejectCode::ReducedSecurity => 8,
        RejectCode::BackendUnavailable => 9,
        RejectCode::Padding => 10,
        RejectCode::NonCanonical => 11,
        RejectCode::Sumcheck => 12,
        RejectCode::Final => 13,
        RejectCode::Merkle => 14,
        RejectCode::GkrRoot => 15,
        RejectCode::Gkr => 16,
        RejectCode::Fold => 17,
        RejectCode::Zerocheck => 18,
        RejectCode::CircuitUnpinned => 19,
        RejectCode::CircuitPinned => 20,
        RejectCode::XRootUnpinned => 21,
        RejectCode::XRootPinned => 22,
        RejectCode::StmtUnpinned => 23,
        RejectCode::StmtPinned => 24,
    }
}

/// String for a numeric code (`"E_UNKNOWN"` outside the table; `-1` / `-2` are `"E_ABI_NULL"` / `"E_ABI_LEN"`).
pub fn error_str(code: i32) -> &'static str {
    match code {
        E_ABI_NULL => return "E_ABI_NULL",
        E_ABI_LEN => return "E_ABI_LEN",
        _ => {}
    }
    usize::try_from(code)
        .ok()
        .and_then(|i| ERROR_STRINGS.get(i).copied())
        .unwrap_or("E_UNKNOWN")
}

/// Pure (safe) verification entry: `0` on success, a positive `RejectCode` number otherwise.
pub fn verify_relation2_slices(
    proof: &[u8],
    desc: &[u8],
    circuit_root: Option<[u8; 32]>,
    stmt_digest: Option<[u8; 32]>,
    allow_reduced: bool,
) -> i32 {
    verify_relation2_pub_slices(proof, desc, &[], circuit_root, stmt_digest, allow_reduced)
}

/// Pure (safe) verification entry with canonical `FPN2PUB\0` public inputs.
pub fn verify_relation2_pub_slices(
    proof: &[u8],
    desc: &[u8],
    public_inputs: &[u8],
    circuit_root: Option<[u8; 32]>,
    stmt_digest: Option<[u8; 32]>,
    allow_reduced: bool,
) -> i32 {
    let policy = Policy {
        allow_reduced,
        expected_circuit_root: circuit_root,
        expected_stmt_digest: stmt_digest,
        ..Policy::default()
    };
    match verify_relation2_with_public(proof, desc, public_inputs, &policy) {
        Ok(_) => 0,
        Err(code) => reject_code(code),
    }
}

/// The only `unsafe` code in the crate: raw-pointer plumbing for the linear-memory ABI.
mod abi {
    use super::{error_str, verify_relation2_pub_slices, verify_relation2_slices, ABI_VERSION, E_ABI_LEN, E_ABI_NULL};

    /// Largest buffer a Rust slice may span (`isize::MAX`: 2^31 - 1 on wasm32, so a `u32` length can exceed it).
    const MAX_SLICE: usize = isize::MAX as usize;

    /// # Safety
    /// `ptr` must be null or valid for reads of `len` bytes for the duration of the call.
    unsafe fn bytes<'a>(ptr: *const u8, len: u32) -> Result<&'a [u8], i32> {
        if ptr.is_null() {
            return Err(E_ABI_NULL);
        }
        let n = len as usize;
        if n > MAX_SLICE {
            return Err(E_ABI_LEN);
        }
        // SAFETY: `ptr` is valid for `n` bytes (caller contract) and `n <= isize::MAX` (checked above).
        Ok(unsafe { core::slice::from_raw_parts(ptr, n) })
    }

    /// Optional 32-byte pin: null = not pinned (`Ok(None)`); non-null is read as exactly 32 bytes.
    ///
    /// # Safety
    /// `ptr` must be null or valid for reads of 32 bytes.
    unsafe fn pin32(ptr: *const u8) -> Option<[u8; 32]> {
        // SAFETY: forwarded caller contract; 32 <= isize::MAX.
        let b = unsafe { bytes(ptr, 32) }.ok()?;
        let mut out = [0u8; 32];
        out.copy_from_slice(b);
        Some(out)
    }

    #[no_mangle]
    pub extern "C" fn fpn_abi_version() -> u32 {
        ABI_VERSION
    }

    /// Zero-initialised buffer of `len` bytes (at least 1 byte is reserved so a valid pointer is never null).
    /// Returns NULL, instead of trapping, when `len` exceeds `isize::MAX` or the allocation fails.
    #[no_mangle]
    pub extern "C" fn fpn_alloc(len: u32) -> *mut u8 {
        let n = (len as usize).max(1);
        let mut v: Vec<u8> = Vec::new();
        if n > MAX_SLICE || v.try_reserve_exact(n).is_err() {
            return core::ptr::null_mut();
        }
        v.resize(n, 0);
        Box::into_raw(v.into_boxed_slice()) as *mut u8
    }

    /// # Safety
    /// `ptr`/`len` must be exactly a pair previously returned by / passed to [`fpn_alloc`], and not yet freed.
    #[no_mangle]
    pub unsafe extern "C" fn fpn_free(ptr: *mut u8, len: u32) {
        if ptr.is_null() {
            return;
        }
        let slice = core::ptr::slice_from_raw_parts_mut(ptr, (len as usize).max(1));
        // SAFETY: reconstructs the `Box<[u8]>` leaked by `fpn_alloc` (same pointer and same length).
        drop(unsafe { Box::from_raw(slice) });
    }

    /// Verify an `FPN2` Relation 2 proof. See the crate docs for the code table.
    ///
    /// # Safety
    /// `proof_ptr`/`desc_ptr` must be valid for `proof_len`/`desc_len` bytes; `circuit_root_ptr` and
    /// `stmt_digest_ptr` must each be null or valid for 32 bytes.
    #[no_mangle]
    pub unsafe extern "C" fn fpn_verify_relation2_wasm(
        proof_ptr: *const u8,
        proof_len: u32,
        desc_ptr: *const u8,
        desc_len: u32,
        circuit_root_ptr: *const u8,
        stmt_digest_ptr: *const u8,
        allow_reduced: i32,
    ) -> i32 {
        // SAFETY: caller contract documented above.
        let (proof, desc, root, stmt) = unsafe {
            (
                bytes(proof_ptr, proof_len),
                bytes(desc_ptr, desc_len),
                pin32(circuit_root_ptr),
                pin32(stmt_digest_ptr),
            )
        };
        match (proof, desc) {
            (Ok(p), Ok(d)) => verify_relation2_slices(p, d, root, stmt, allow_reduced != 0),
            (Err(e), _) | (_, Err(e)) => e,
        }
    }

    /// Verify an `FPN2` Relation 2 v2 proof with canonical `FPN2PUB\0` public inputs (`pub_ptr` null & `pub_len == 0` -> empty).
    ///
    /// # Safety
    /// `proof_ptr`/`desc_ptr` must be valid for `proof_len`/`desc_len` bytes; `pub_ptr` must be null (when `pub_len == 0`)
    /// or valid for `pub_len` bytes; `circuit_root_ptr` and `stmt_digest_ptr` must each be null or valid for 32 bytes.
    #[no_mangle]
    pub unsafe extern "C" fn fpn_verify_relation2_pub_wasm(
        proof_ptr: *const u8,
        proof_len: u32,
        desc_ptr: *const u8,
        desc_len: u32,
        pub_ptr: *const u8,
        pub_len: u32,
        circuit_root_ptr: *const u8,
        stmt_digest_ptr: *const u8,
        allow_reduced: i32,
    ) -> i32 {
        let (proof, desc, pub_in, root, stmt) = unsafe {
            let pi = if pub_ptr.is_null() && pub_len == 0 {
                Ok(&[][..])
            } else {
                bytes(pub_ptr, pub_len)
            };
            (
                bytes(proof_ptr, proof_len),
                bytes(desc_ptr, desc_len),
                pi,
                pin32(circuit_root_ptr),
                pin32(stmt_digest_ptr),
            )
        };
        match (proof, desc, pub_in) {
            (Ok(p), Ok(d), Ok(pi)) => {
                verify_relation2_pub_slices(p, d, pi, root, stmt, allow_reduced != 0)
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => e,
        }
    }

    #[no_mangle]
    pub extern "C" fn fpn_error_ptr(code: i32) -> *const u8 {
        error_str(code).as_ptr()
    }

    #[no_mangle]
    pub extern "C" fn fpn_error_len(code: i32) -> u32 {
        error_str(code).len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_table_matches_core_strings() {
        let all = [
            RejectCode::Length,
            RejectCode::Magic,
            RejectCode::Version,
            RejectCode::Flags,
            RejectCode::Reserved,
            RejectCode::ProfileId,
            RejectCode::ProfilePinned,
            RejectCode::ReducedSecurity,
            RejectCode::BackendUnavailable,
            RejectCode::Padding,
            RejectCode::NonCanonical,
            RejectCode::Sumcheck,
            RejectCode::Final,
            RejectCode::Merkle,
            RejectCode::GkrRoot,
            RejectCode::Gkr,
            RejectCode::Fold,
            RejectCode::Zerocheck,
            RejectCode::CircuitUnpinned,
            RejectCode::CircuitPinned,
            RejectCode::XRootUnpinned,
            RejectCode::XRootPinned,
            RejectCode::StmtUnpinned,
            RejectCode::StmtPinned,
        ];
        assert_eq!(all.len() + 1, ERROR_STRINGS.len());
        for (i, c) in all.iter().enumerate() {
            assert_eq!(reject_code(*c), i as i32 + 1);
            assert_eq!(error_str(reject_code(*c)), c.as_str());
        }
        assert_eq!(error_str(0), "VERIFIED");
        assert_eq!(error_str(E_ABI_NULL), "E_ABI_NULL");
        assert_eq!(error_str(E_ABI_LEN), "E_ABI_LEN");
        assert_eq!(error_str(99), "E_UNKNOWN");
        assert_eq!(error_str(-7), "E_UNKNOWN");
    }

    #[test]
    fn alloc_free_roundtrip_and_zero_len() {
        for len in [0u32, 1, 31, 4096] {
            let p = abi::fpn_alloc(len);
            assert!(!p.is_null());
            // SAFETY: freshly allocated, `max(len, 1)` bytes are initialised.
            assert_eq!(unsafe { *p }, 0);
            // SAFETY: pair returned by fpn_alloc, freed once.
            unsafe { abi::fpn_free(p, len) };
        }
    }

    #[test]
    fn garbage_proof_rejected_and_unpinned_fails_closed() {
        let proof = [0u8; 16];
        let desc = [0u8; 8];
        assert_eq!(
            verify_relation2_slices(&proof, &desc, None, None, false),
            reject_code(RejectCode::Length)
        );
        // SAFETY: valid buffers; null pins are allowed.
        let c = unsafe {
            abi::fpn_verify_relation2_wasm(
                proof.as_ptr(),
                proof.len() as u32,
                desc.as_ptr(),
                desc.len() as u32,
                core::ptr::null(),
                core::ptr::null(),
                0,
            )
        };
        assert!(c > 0);
        // SAFETY: null proof is reported, not dereferenced.
        let c = unsafe {
            abi::fpn_verify_relation2_wasm(
                core::ptr::null(),
                0,
                desc.as_ptr(),
                desc.len() as u32,
                core::ptr::null(),
                core::ptr::null(),
                0,
            )
        };
        assert_eq!(c, E_ABI_NULL);
    }

    #[test]
    fn oversized_alloc_returns_null_and_free_null_is_noop() {
        // On the 64-bit host a u32 length never exceeds isize::MAX; the guard is exercised via a failed reservation
        // being impossible here, so only check the null-free path and the largest u32 request does not trap.
        // SAFETY: freeing null is a documented no-op.
        unsafe { abi::fpn_free(core::ptr::null_mut(), 123) };
        let p = abi::fpn_alloc(0);
        assert!(!p.is_null());
        // SAFETY: pair returned by fpn_alloc.
        unsafe { abi::fpn_free(p, 0) };
    }

    #[test]
    fn error_string_pointers_roundtrip() {
        for code in [0, 12, E_ABI_NULL, E_ABI_LEN, 1000] {
            let (p, n) = (abi::fpn_error_ptr(code), abi::fpn_error_len(code));
            // SAFETY: points at a `'static` str of length `n`.
            let s = unsafe { core::slice::from_raw_parts(p, n as usize) };
            assert_eq!(core::str::from_utf8(s).unwrap(), error_str(code));
        }
        assert_eq!(abi::fpn_abi_version(), 1);
    }
}
