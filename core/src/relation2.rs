// SPDX-License-Identifier: Apache-2.0
//! Relation 2 (`LLM_INFERENCE_V2`, `specs/11-wire-format.md` §6):
//! Standalone, zero-dependency, panic-free Rust verifier for fixed-size `FPN2` containers backed by a
//! canonical public `CircuitDesc` (pinned by `circuit_root = BLAKE2b-256("FPN2-CDESC-v2", desc)` and
//! bound to caller-pinned `stmt_digest = BLAKE2b-256("FPN2-STMT-v2", canonical_statement)`).
//!
//! Security hardening (closing all v1.0 security audit findings):
//!   * Independent left/right denominator blinders (`m = m_mask - 1` holds `(0, d_L)` on left,
//!     `(0, d_R)` on right) so layer-0 child denominator ratio `dl0 / dr0` is uniformly random in `E*`.
//!   * Minimum query floor `MIN_STANDARD_QUERIES = 72` enforced on `STANDARD`-tier profiles.
//!   * Pin-before-decode: `circuit_root` and `stmt_digest` are verified BEFORE parsing `raw_desc`;
//!     all `Vec::with_capacity` allocations are capped by remaining input bytes; every index, width,
//!     shift, alignment, extent, and non-overlap constraint is validated before evaluation (panic-free).
//!   * Only linear GKR numerator tags `0` (const 1) and `1` (linear AST) are admitted (`>= 2` rejected).

use crate::blake2b::blake2b;
use crate::field::{eq_pt, lagrange_eval, Fp, Fp3};
use crate::folded_gkr::eq1;
use crate::multi_gkr::{verify_multi_gkr, MultiGkrLayout};
use crate::multi_pcs::{tail_len_for, verify_multi_open, MultiPcsLayout};
use crate::profile::{lookup as lookup_profile, Relation, SecurityTier, HEADER_LEN};
use crate::transcript::{Fpn2Transcript, LABEL_V2};
use crate::verify::{Policy, RejectCode};
use crate::wire::Fpn2Header;

pub const DESC_MAGIC: &[u8; 8] = b"FPN2DESC";
pub const PUB_MAGIC: &[u8; 8] = b"FPN2PUB\0";
pub const DESC_VERSION: u16 = 1;
pub const DESC_VERSION_V2: u16 = 2;
pub const PERSONAL_CDESC: &[u8; 16] = b"FPN2-CDESC-v2\0\0\0";
pub const PERSONAL_STMT: &[u8; 16] = b"FPN2-STMT-v2\0\0\0\0";
/// Minimum rate-1/8 Basefold queries required under `SecurityTier::Standard` for v1 (`DESC_VERSION = 1`).
pub const MIN_STANDARD_QUERIES: usize = 72;
/// Unique-decoding rate-1/8 query floor (`(9/16)^128 <= 2^-106`) enforced on multi-phase v2 (`DESC_VERSION = 2`).
pub const MIN_STANDARD_QUERIES_V2: usize = 128;

// ----------------------------------------------------------------------------- CircuitDesc AST & types
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VecPlace {
    pub group_idx: usize,
    pub offset: usize,
    pub nbits: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewRef {
    pub place: VecPlace,
    pub shift: i32,
    pub varmap: Vec<Option<usize>>,
    pub varmap_const: Vec<u8>,
    pub fixed: Vec<(usize, u8)>,
}

/// Compact arena-indexed symbolic expression AST over sumcheck/GKR cube variables and view claims.
/// Stored in a contiguous `AstArena` so WASM32 and native verifiers perform zero per-node heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AstNode {
    Const(Fp3),
    ViewAtom(u32),
    EqZc {
        start: u32,
        len: u8,
    },
    SelLt {
        vars_start: u32,
        vars_len: u8,
        limit: u64,
        fix_start: u32,
        fix_len: u8,
    },
    IndexP {
        vars_start: u32,
        vars_len: u8,
        scale: Fp3,
        fix_start: u32,
        fix_len: u8,
    },
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Scale(Fp3, u32),
    /// Fiat–Shamir `Fp3` challenge squeezed at the end of declarative commit phase `phase` (v2 only).
    Challenge {
        phase: u8,
        idx: u16,
    },
    /// Public `Fp` scalar input `public_inputs.vals[idx]` (v2 only; absorbed into Fiat–Shamir).
    Public(u16),
    /// Exact Horner evaluation of `public_inputs.seqs[seq_idx]` at `Challenge(phase, ch_idx)` (v2 only).
    PublicHorner {
        seq_idx: u16,
        phase: u8,
        ch_idx: u16,
    },
}

/// Contiguous zero-fragmentation AST storage for a GKR batch or Sumcheck instance.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AstArena {
    pub nodes: Vec<AstNode>,
    pub vars: Vec<u8>,
    pub fixed: Vec<(u8, u8)>,
}

/// Canonical public inputs bound to a `DESC_VERSION_V2` Relation 2 statement (`FPN2PUB\0`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PublicInputs {
    pub vals: Vec<Fp>,
    pub seqs: Vec<Vec<Fp>>,
}

pub fn decode_public_inputs(raw: &[u8]) -> Result<PublicInputs, RejectCode> {
    let mut c = Cur { b: raw, off: 0 };
    if c.take(8)? != PUB_MAGIC {
        return Err(RejectCode::Magic);
    }
    let n_vals = c.u16_count(8)?;
    let mut vals = Vec::with_capacity(n_vals);
    for _ in 0..n_vals {
        let v = Fp::decode(c.take(8)?).map_err(|_| RejectCode::NonCanonical)?;
        vals.push(v);
    }
    let n_seqs = c.u16_count(4)?;
    let mut seqs = Vec::with_capacity(n_seqs);
    for _ in 0..n_seqs {
        let len = c.u32_count(8)?;
        let mut seq = Vec::with_capacity(len);
        for _ in 0..len {
            let v = Fp::decode(c.take(8)?).map_err(|_| RejectCode::NonCanonical)?;
            seq.push(v);
        }
        seqs.push(seq);
    }
    if c.remaining() != 0 {
        return Err(RejectCode::Length);
    }
    Ok(PublicInputs { vals, seqs })
}

/// One declarative commit-then-squeeze phase in a multi-phase `CircuitDesc` v2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseDesc {
    pub n_groups: usize,
    pub n_challenges: usize,
}

/// One aligned lookup block inside a GKR batch (strictly linear numerator: const 1 or linear AST).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GkrBlockDesc {
    pub offset: usize,
    pub nbits: usize,
    pub tid: u64,
    pub col_exprs: Vec<u32>,
    pub num_expr: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GkrBatchDesc {
    pub s: usize,
    pub m_mask: usize,
    pub aux_place: VecPlace,
    pub view_refs: Vec<ViewRef>,
    pub arena: AstArena,
    pub blocks: Vec<GkrBlockDesc>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SumcheckDesc {
    pub nv: usize,
    pub deg: usize,
    pub n_constraints: usize,
    pub mask_place: VecPlace,
    pub view_refs: Vec<ViewRef>,
    pub arena: AstArena,
    pub constraints: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CircuitDesc {
    pub version: u16,
    pub n_max: usize,
    pub queries: usize,
    pub group_ns: Vec<usize>,
    pub phases: Vec<PhaseDesc>,
    pub n_public_vals: usize,
    pub n_public_seqs: usize,
    pub gkr_batches: Vec<GkrBatchDesc>,
    pub sumchecks: Vec<SumcheckDesc>,
}

pub fn circuit_desc_root(raw_desc: &[u8]) -> [u8; 32] {
    let d = blake2b(32, PERSONAL_CDESC, raw_desc);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

pub fn stmt_digest_bytes(raw_stmt: &[u8]) -> [u8; 32] {
    let d = blake2b(32, PERSONAL_STMT, raw_stmt);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

// ----------------------------------------------------------------------------- Bounded binary decoder
struct Cur<'a> {
    b: &'a [u8],
    off: usize,
}

impl<'a> Cur<'a> {
    fn remaining(&self) -> usize {
        self.b.len().saturating_sub(self.off)
    }
    fn check_count(&self, count: usize, min_elem_bytes: usize) -> Result<usize, RejectCode> {
        let need = count.checked_mul(min_elem_bytes).ok_or(RejectCode::Length)?;
        if need > self.remaining() {
            return Err(RejectCode::Length);
        }
        Ok(count)
    }
    fn u8_count(&mut self, min_elem_bytes: usize) -> Result<usize, RejectCode> {
        let n = self.u8()? as usize;
        self.check_count(n, min_elem_bytes)
    }
    fn u16_count(&mut self, min_elem_bytes: usize) -> Result<usize, RejectCode> {
        let n = self.u16()? as usize;
        self.check_count(n, min_elem_bytes)
    }
    fn u32_count(&mut self, min_elem_bytes: usize) -> Result<usize, RejectCode> {
        let n = self.u32()? as usize;
        self.check_count(n, min_elem_bytes)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], RejectCode> {
        let end = self.off.checked_add(n).ok_or(RejectCode::Length)?;
        if end > self.b.len() {
            return Err(RejectCode::Length);
        }
        let s = &self.b[self.off..end];
        self.off = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, RejectCode> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, RejectCode> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, RejectCode> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, RejectCode> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, RejectCode> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn fp3(&mut self) -> Result<Fp3, RejectCode> {
        Fp3::decode(self.take(24)?).map_err(|_| RejectCode::NonCanonical)
    }
}

fn validate_place(
    place: &VecPlace,
    group_ns: &[usize],
    queries: usize,
) -> Result<(), RejectCode> {
    if place.group_idx >= group_ns.len() {
        return Err(RejectCode::NonCanonical);
    }
    let ng = group_ns[place.group_idx];
    if place.nbits >= ng {
        return Err(RejectCode::NonCanonical);
    }
    let sz = 1usize << place.nbits;
    let cap = (1usize << ng).saturating_sub(tail_len_for(queries));
    if !place.offset.is_multiple_of(sz) {
        return Err(RejectCode::NonCanonical);
    }
    let end = place.offset.checked_add(sz).ok_or(RejectCode::NonCanonical)?;
    if end > cap {
        return Err(RejectCode::NonCanonical);
    }
    Ok(())
}

fn decode_place(
    c: &mut Cur<'_>,
    group_ns: &[usize],
    queries: usize,
) -> Result<VecPlace, RejectCode> {
    let group_idx = c.u16()? as usize;
    let offset = c.u32()? as usize;
    let nbits = c.u8()? as usize;
    let pl = VecPlace {
        group_idx,
        offset,
        nbits,
    };
    validate_place(&pl, group_ns, queries)?;
    Ok(pl)
}

fn decode_view_ref(
    c: &mut Cur<'_>,
    group_ns: &[usize],
    queries: usize,
    cube_nv: usize,
    forbid_boolean_fixed: bool,
) -> Result<ViewRef, RejectCode> {
    let place = decode_place(c, group_ns, queries)?;
    let shift = c.i32()?;
    if shift.unsigned_abs() as u64 >= (1u64 << place.nbits) {
        return Err(RejectCode::NonCanonical);
    }
    let vlen = c.u8()? as usize;
    if vlen != place.nbits {
        return Err(RejectCode::NonCanonical);
    }
    c.check_count(vlen, 2)?;
    let mut varmap = Vec::with_capacity(vlen);
    let mut varmap_const = Vec::with_capacity(vlen);
    for _ in 0..vlen {
        let tag = c.u8()?;
        let val = c.u8()?;
        if tag == 0 {
            let vidx = val as usize;
            if vidx >= cube_nv {
                return Err(RejectCode::NonCanonical);
            }
            varmap.push(Some(vidx));
            varmap_const.push(0);
        } else if tag == 1 && val <= 1 {
            varmap.push(None);
            varmap_const.push(val);
        } else {
            return Err(RejectCode::NonCanonical);
        }
    }
    // ZK descriptor admissibility (specs/03 §4.8): v2 rejects 1-cell / all-Boolean-fixed views
    // that would evaluate a committed witness coefficient at a fixed Boolean point in the clear.
    if forbid_boolean_fixed && (place.nbits == 0 || varmap.iter().all(|v| v.is_none())) {
        return Err(RejectCode::NonCanonical);
    }
    let flen = c.u8()? as usize;
    c.check_count(flen, 2)?;
    let mut fixed = Vec::with_capacity(flen);
    for _ in 0..flen {
        let var = c.u8()? as usize;
        let bit = c.u8()?;
        if var >= cube_nv || bit > 1 {
            return Err(RejectCode::NonCanonical);
        }
        fixed.push((var, bit));
    }
    Ok(ViewRef {
        place,
        shift,
        varmap,
        varmap_const,
        fixed,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_ast(
    c: &mut Cur<'_>,
    arena: &mut AstArena,
    depth: usize,
    cube_nv: usize,
    n_views: usize,
    allow_eqzc: bool,
    phases: &[PhaseDesc],
    n_public_vals: usize,
    n_public_seqs: usize,
    allow_v2: bool,
) -> Result<u32, RejectCode> {
    if depth > 64 {
        return Err(RejectCode::Length);
    }
    let node = match c.u8()? {
        0 => AstNode::Const(c.fp3()?),
        1 => {
            let idx = c.u32()?;
            if (idx as usize) >= n_views {
                return Err(RejectCode::NonCanonical);
            }
            AstNode::ViewAtom(idx)
        }
        2 => {
            if !allow_eqzc {
                return Err(RejectCode::NonCanonical);
            }
            let n = c.u8()?;
            c.check_count(n as usize, 1)?;
            let start = arena.vars.len() as u32;
            for _ in 0..n {
                let v = c.u8()?;
                if (v as usize) >= cube_nv {
                    return Err(RejectCode::NonCanonical);
                }
                arena.vars.push(v);
            }
            AstNode::EqZc { start, len: n }
        }
        3 => {
            let n = c.u8()?;
            if n > 63 {
                return Err(RejectCode::NonCanonical);
            }
            c.check_count(n as usize, 1)?;
            let vars_start = arena.vars.len() as u32;
            for _ in 0..n {
                let v = c.u8()?;
                if (v as usize) >= cube_nv {
                    return Err(RejectCode::NonCanonical);
                }
                arena.vars.push(v);
            }
            let limit = c.u64()?;
            let fn_ = c.u8()?;
            c.check_count(fn_ as usize, 2)?;
            let fix_start = arena.fixed.len() as u32;
            for _ in 0..fn_ {
                let v = c.u8()?;
                let b = c.u8()?;
                if (v as usize) >= cube_nv || b > 1 {
                    return Err(RejectCode::NonCanonical);
                }
                arena.fixed.push((v, b));
            }
            AstNode::SelLt {
                vars_start,
                vars_len: n,
                limit,
                fix_start,
                fix_len: fn_,
            }
        }
        4 => {
            let n = c.u8()?;
            if n > 63 {
                return Err(RejectCode::NonCanonical);
            }
            c.check_count(n as usize, 1)?;
            let vars_start = arena.vars.len() as u32;
            for _ in 0..n {
                let v = c.u8()?;
                if (v as usize) >= cube_nv {
                    return Err(RejectCode::NonCanonical);
                }
                arena.vars.push(v);
            }
            let scale = c.fp3()?;
            let fn_ = c.u8()?;
            c.check_count(fn_ as usize, 2)?;
            let fix_start = arena.fixed.len() as u32;
            for _ in 0..fn_ {
                let v = c.u8()?;
                let b = c.u8()?;
                if (v as usize) >= cube_nv || b > 1 {
                    return Err(RejectCode::NonCanonical);
                }
                arena.fixed.push((v, b));
            }
            AstNode::IndexP {
                vars_start,
                vars_len: n,
                scale,
                fix_start,
                fix_len: fn_,
            }
        }
        5 => {
            let a = decode_ast(c, arena, depth + 1, cube_nv, n_views, allow_eqzc, phases, n_public_vals, n_public_seqs, allow_v2)?;
            let b = decode_ast(c, arena, depth + 1, cube_nv, n_views, allow_eqzc, phases, n_public_vals, n_public_seqs, allow_v2)?;
            AstNode::Add(a, b)
        }
        6 => {
            let a = decode_ast(c, arena, depth + 1, cube_nv, n_views, allow_eqzc, phases, n_public_vals, n_public_seqs, allow_v2)?;
            let b = decode_ast(c, arena, depth + 1, cube_nv, n_views, allow_eqzc, phases, n_public_vals, n_public_seqs, allow_v2)?;
            AstNode::Sub(a, b)
        }
        7 => {
            let a = decode_ast(c, arena, depth + 1, cube_nv, n_views, allow_eqzc, phases, n_public_vals, n_public_seqs, allow_v2)?;
            let b = decode_ast(c, arena, depth + 1, cube_nv, n_views, allow_eqzc, phases, n_public_vals, n_public_seqs, allow_v2)?;
            AstNode::Mul(a, b)
        }
        8 => {
            let s = c.fp3()?;
            let a = decode_ast(c, arena, depth + 1, cube_nv, n_views, allow_eqzc, phases, n_public_vals, n_public_seqs, allow_v2)?;
            AstNode::Scale(s, a)
        }
        9 => {
            if !allow_v2 {
                return Err(RejectCode::NonCanonical);
            }
            let phase = c.u8()?;
            let idx = c.u16()?;
            if (phase as usize) >= phases.len() || (idx as usize) >= phases[phase as usize].n_challenges {
                return Err(RejectCode::NonCanonical);
            }
            AstNode::Challenge { phase, idx }
        }
        10 => {
            if !allow_v2 {
                return Err(RejectCode::NonCanonical);
            }
            let idx = c.u16()?;
            if (idx as usize) >= n_public_vals {
                return Err(RejectCode::NonCanonical);
            }
            AstNode::Public(idx)
        }
        11 => {
            if !allow_v2 {
                return Err(RejectCode::NonCanonical);
            }
            let seq_idx = c.u16()?;
            let phase = c.u8()?;
            let ch_idx = c.u16()?;
            if (seq_idx as usize) >= n_public_seqs
                || (phase as usize) >= phases.len()
                || (ch_idx as usize) >= phases[phase as usize].n_challenges
            {
                return Err(RejectCode::NonCanonical);
            }
            AstNode::PublicHorner {
                seq_idx,
                phase,
                ch_idx,
            }
        }
        _ => return Err(RejectCode::NonCanonical),
    };
    let id = u32::try_from(arena.nodes.len()).map_err(|_| RejectCode::Length)?;
    arena.nodes.push(node);
    Ok(id)
}

pub fn decode_circuit_desc(raw: &[u8]) -> Result<CircuitDesc, RejectCode> {
    let mut c = Cur { b: raw, off: 0 };
    if c.take(8)? != DESC_MAGIC {
        return Err(RejectCode::Magic);
    }
    let version = c.u16()?;
    if version != DESC_VERSION && version != DESC_VERSION_V2 {
        return Err(RejectCode::Version);
    }
    let n_max = c.u8()? as usize;
    let queries = c.u16()? as usize;
    let n_groups = c.u16_count(1)?;
    let mut group_ns = Vec::with_capacity(n_groups);
    for _ in 0..n_groups {
        group_ns.push(c.u8()? as usize);
    }
    let _ = MultiPcsLayout::new(n_max, queries, group_ns.clone())?;

    let (phases, n_public_vals, n_public_seqs) = if version == DESC_VERSION_V2 {
        let n_phases = c.u8_count(4)?;
        if !(1..=64).contains(&n_phases) {
            return Err(RejectCode::NonCanonical);
        }
        let mut ps = Vec::with_capacity(n_phases);
        let mut g_sum = 0usize;
        for _ in 0..n_phases {
            let ng = c.u16()? as usize;
            let nch = c.u16()? as usize;
            if nch > 4096 {
                return Err(RejectCode::NonCanonical);
            }
            g_sum = g_sum.checked_add(ng).ok_or(RejectCode::NonCanonical)?;
            ps.push(PhaseDesc {
                n_groups: ng,
                n_challenges: nch,
            });
        }
        if g_sum != n_groups {
            return Err(RejectCode::NonCanonical);
        }
        let npv = c.u16()? as usize;
        let nps = c.u16()? as usize;
        if npv > 4096 || nps > 256 {
            return Err(RejectCode::NonCanonical);
        }
        (ps, npv, nps)
    } else {
        (
            vec![PhaseDesc {
                n_groups,
                n_challenges: 0,
            }],
            0,
            0,
        )
    };
    let allow_v2 = version == DESC_VERSION_V2;

    let n_gkr = c.u16_count(18)?;
    let mut gkr_batches = Vec::with_capacity(n_gkr);
    for _ in 0..n_gkr {
        let s = c.u8()? as usize;
        let m_mask = c.u16()? as usize;
        let gl = MultiGkrLayout::new(s, m_mask)?;
        let aux_place = decode_place(&mut c, &group_ns, queries)?;
        if (1usize << aux_place.nbits) < gl.libra_coeff_count() + 2 * gl.m_mask {
            return Err(RejectCode::NonCanonical);
        }
        let n_views = c.u32_count(13)?;
        let mut view_refs = Vec::with_capacity(n_views);
        for _ in 0..n_views {
            view_refs.push(decode_view_ref(&mut c, &group_ns, queries, s, allow_v2)?);
        }
        let n_blocks = c.u32_count(15)?;
        let mut arena = AstArena::default();
        let mut blocks = Vec::with_capacity(n_blocks);
        let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(n_blocks);
        let half = gl.half();
        let n_leaves = gl.n_leaves();
        let lim_l = half - gl.m_mask;
        let lim_r = n_leaves - gl.m_mask;
        for _ in 0..n_blocks {
            let offset = c.u32()? as usize;
            let nbits = c.u8()? as usize;
            if nbits >= s {
                return Err(RejectCode::NonCanonical);
            }
            let sz = 1usize << nbits;
            let end = offset.checked_add(sz).ok_or(RejectCode::NonCanonical)?;
            if !offset.is_multiple_of(sz) {
                return Err(RejectCode::NonCanonical);
            }
            // Must fit entirely inside left real region [0, lim_l) or right real region [half, lim_r)
            let in_left = end <= lim_l;
            let in_right = offset >= half && end <= lim_r;
            if !in_left && !in_right {
                return Err(RejectCode::NonCanonical);
            }
            intervals.push((offset, end));

            let tid = c.u64()?;
            let n_cols = c.u8_count(1)?;
            let mut col_exprs = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                col_exprs.push(decode_ast(&mut c, &mut arena, 0, nbits, n_views, false, &phases, n_public_vals, n_public_seqs, allow_v2)?);
            }
            let num_kind = c.u8()?;
            let num_expr = match num_kind {
                0 => None,
                1 => Some(decode_ast(&mut c, &mut arena, 0, nbits, n_views, false, &phases, n_public_vals, n_public_seqs, allow_v2)?),
                // Reject unbound tag 2 and any other unknown tag fail-closed!
                _ => return Err(RejectCode::NonCanonical),
            };
            blocks.push(GkrBlockDesc {
                offset,
                nbits,
                tid,
                col_exprs,
                num_expr,
            });
        }
        // Verify GKR blocks are pairwise disjoint
        intervals.sort_unstable();
        for pair in intervals.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(RejectCode::NonCanonical);
            }
        }
        gkr_batches.push(GkrBatchDesc {
            s,
            m_mask,
            aux_place,
            view_refs,
            arena,
            blocks,
        });
    }

    let n_sc = c.u16_count(17)?;
    let mut sumchecks = Vec::with_capacity(n_sc);
    for _ in 0..n_sc {
        let nv = c.u8()? as usize;
        let deg = c.u8()? as usize;
        if !(1..=28).contains(&nv) || !(1..=16).contains(&deg) {
            return Err(RejectCode::NonCanonical);
        }
        let n_constraints = c.u32_count(1)?;
        let mask_place = decode_place(&mut c, &group_ns, queries)?;
        if (1usize << mask_place.nbits) < nv * (deg + 1) {
            return Err(RejectCode::NonCanonical);
        }
        let n_views = c.u32_count(13)?;
        let mut view_refs = Vec::with_capacity(n_views);
        for _ in 0..n_views {
            view_refs.push(decode_view_ref(&mut c, &group_ns, queries, nv, allow_v2)?);
        }
        let mut arena = AstArena {
            nodes: Vec::with_capacity(n_constraints.saturating_mul(8).min(c.remaining())),
            vars: Vec::new(),
            fixed: Vec::new(),
        };
        let mut constraints = Vec::with_capacity(n_constraints);
        for _ in 0..n_constraints {
            constraints.push(decode_ast(&mut c, &mut arena, 0, nv, n_views, true, &phases, n_public_vals, n_public_seqs, allow_v2)?);
        }
        sumchecks.push(SumcheckDesc {
            nv,
            deg,
            n_constraints,
            mask_place,
            view_refs,
            arena,
            constraints,
        });
    }

    if c.off != raw.len() {
        return Err(RejectCode::Length);
    }
    Ok(CircuitDesc {
        version,
        n_max,
        queries,
        group_ns,
        phases,
        n_public_vals,
        n_public_seqs,
        gkr_batches,
        sumchecks,
    })
}

// ----------------------------------------------------------------------------- MLE & AST evaluation helpers
fn ind_fixed(fixed: &[(usize, u8)], r: &[Fp3]) -> Fp3 {
    let mut acc = Fp3::ONE;
    for &(v, b) in fixed {
        acc = acc.mul(if b == 1 { r[v] } else { Fp3::ONE.sub(r[v]) });
    }
    acc
}

fn mle_lt(z: &[Fp3], n: u64) -> Fp3 {
    let bits = z.len();
    if bits == 0 {
        return if n > 0 { Fp3::ONE } else { Fp3::ZERO };
    }
    if n == 0 {
        return Fp3::ZERO;
    }
    if n >= (1u64 << bits) {
        return Fp3::ONE;
    }
    let mut acc = Fp3::ZERO;
    let mut pref = Fp3::ONE;
    for i in (0..bits).rev() {
        let zi = z[i];
        if (n >> i) & 1 == 1 {
            acc = acc.add(pref.mul(Fp3::ONE.sub(zi)));
            pref = pref.mul(zi);
        } else {
            pref = pref.mul(Fp3::ONE.sub(zi));
        }
    }
    acc
}

fn mle_shift(r: &[Fp3], alpha: &[Fp3], delta: u64) -> Fp3 {
    let n = r.len();
    if delta >= (1u64 << n) {
        return Fp3::ZERO;
    }
    let mut f = [Fp3::ONE, Fp3::ZERO];
    for i in 0..n {
        let d = ((delta >> i) & 1) as usize;
        let mut g = [Fp3::ZERO, Fp3::ZERO];
        for c in 0..2 {
            if f[c] == Fp3::ZERO {
                continue;
            }
            for xb in 0..2 {
                let s = xb + d + c;
                let yb = s & 1;
                let c2 = s >> 1;
                let rx = if xb == 1 { r[i] } else { Fp3::ONE.sub(r[i]) };
                let ay = if yb == 1 {
                    alpha[i]
                } else {
                    Fp3::ONE.sub(alpha[i])
                };
                g[c2] = g[c2].add(f[c].mul(rx.mul(ay)));
            }
        }
        f = g;
    }
    f[0]
}

fn mle_shift_signed(r: &[Fp3], alpha: &[Fp3], delta: i32) -> Fp3 {
    if delta >= 0 {
        mle_shift(r, alpha, delta as u64)
    } else {
        mle_shift(alpha, r, delta.unsigned_abs() as u64)
    }
}

fn ind_fixed_u8(fixed: &[(u8, u8)], r: &[Fp3]) -> Fp3 {
    let mut acc = Fp3::ONE;
    for &(v, b) in fixed {
        let rv = r[v as usize];
        acc = acc.mul(if b == 1 { rv } else { Fp3::ONE.sub(rv) });
    }
    acc
}

fn eval_ast(
    arena: &AstArena,
    node_id: u32,
    r: &[Fp3],
    r_zc: &[Fp3],
    view_vals: &[Fp3],
    challenges: &[Vec<Fp3>],
    pub_inputs: &PublicInputs,
) -> Fp3 {
    match arena.nodes[node_id as usize] {
        AstNode::Const(c) => c,
        AstNode::ViewAtom(idx) => view_vals[idx as usize],
        AstNode::EqZc { start, len } => {
            let s = start as usize;
            let mut acc = Fp3::ONE;
            for &v in &arena.vars[s..s + (len as usize)] {
                let vi = v as usize;
                acc = acc.mul(eq1(r_zc[vi], r[vi]));
            }
            acc
        }
        AstNode::SelLt {
            vars_start,
            vars_len,
            limit,
            fix_start,
            fix_len,
        } => {
            let vs = vars_start as usize;
            let vl = vars_len as usize;
            let mut z = [Fp3::ZERO; 64];
            for (k, &v) in arena.vars[vs..vs + vl].iter().enumerate() {
                z[k] = r[v as usize];
            }
            let fs = fix_start as usize;
            let fl = fix_len as usize;
            ind_fixed_u8(&arena.fixed[fs..fs + fl], r).mul(mle_lt(&z[..vl], limit))
        }
        AstNode::IndexP {
            vars_start,
            vars_len,
            scale,
            fix_start,
            fix_len,
        } => {
            let vs = vars_start as usize;
            let vl = vars_len as usize;
            let mut sum = Fp3::ZERO;
            for (k, &v) in arena.vars[vs..vs + vl].iter().enumerate() {
                sum = sum.add(r[v as usize].scale(Fp::new(1u64 << k)));
            }
            let fs = fix_start as usize;
            let fl = fix_len as usize;
            ind_fixed_u8(&arena.fixed[fs..fs + fl], r).mul(scale.mul(sum))
        }
        AstNode::Add(a, b) => eval_ast(arena, a, r, r_zc, view_vals, challenges, pub_inputs)
            .add(eval_ast(arena, b, r, r_zc, view_vals, challenges, pub_inputs)),
        AstNode::Sub(a, b) => eval_ast(arena, a, r, r_zc, view_vals, challenges, pub_inputs)
            .sub(eval_ast(arena, b, r, r_zc, view_vals, challenges, pub_inputs)),
        AstNode::Mul(a, b) => eval_ast(arena, a, r, r_zc, view_vals, challenges, pub_inputs)
            .mul(eval_ast(arena, b, r, r_zc, view_vals, challenges, pub_inputs)),
        AstNode::Scale(s, a) => s.mul(eval_ast(arena, a, r, r_zc, view_vals, challenges, pub_inputs)),
        AstNode::Challenge { phase, idx } => challenges[phase as usize][idx as usize],
        AstNode::Public(idx) => Fp3::from_fp(pub_inputs.vals[idx as usize]),
        AstNode::PublicHorner {
            seq_idx,
            phase,
            ch_idx,
        } => {
            let ch = challenges[phase as usize][ch_idx as usize];
            let mut acc = Fp3::ZERO;
            for &tok in &pub_inputs.seqs[seq_idx as usize] {
                acc = acc.mul(ch).add(Fp3::from_fp(tok));
            }
            acc
        }
    }
}

fn block_ind_at(offset: usize, nbits: usize, r_full: &[Fp3]) -> Fp3 {
    let mut acc = Fp3::ONE;
    for (b, &rb) in r_full.iter().enumerate().skip(nbits) {
        acc = acc.mul(if (offset >> b) & 1 == 1 {
            rb
        } else {
            Fp3::ONE.sub(rb)
        });
    }
    acc
}

fn local_point_of(vr: &ViewRef, r: &[Fp3]) -> Vec<Fp3> {
    vr.varmap
        .iter()
        .zip(vr.varmap_const.iter())
        .map(|(v, &cb)| match v {
            Some(idx) => r[*idx],
            None => Fp3::from_u64(cb as u64),
        })
        .collect()
}

// ----------------------------------------------------------------------------- PCS claim accumulator
#[derive(Clone, Debug)]
enum ClaimSpec {
    Pt(Vec<Fp3>),
    Sh(Vec<Fp3>, i32),
    Pw(Vec<Fp3>, usize),
    LinearIdx(Vec<(usize, Fp3)>),
}

struct GroupClaim {
    place: VecPlace,
    spec: ClaimSpec,
    val: Fp3,
}

fn eval_claim_weight_mle(cl: &GroupClaim, r_sub: &[Fp3]) -> Fp3 {
    let nbits = cl.place.nbits;
    match &cl.spec {
        ClaimSpec::Pt(r) => eq_pt(r, r_sub),
        ClaimSpec::Sh(r, delta) => mle_shift_signed(r, r_sub, *delta),
        ClaimSpec::Pw(r, d) => {
            let mut acc = Fp3::ZERO;
            for (i, &ri) in r.iter().enumerate() {
                let mut pw = Fp3::ONE;
                for k in 0..=*d {
                    let idx = i * (*d + 1) + k;
                    let mut eq_v = Fp3::ONE;
                    for (b, &rb) in r_sub.iter().enumerate().take(nbits) {
                        eq_v = eq_v.mul(if (idx >> b) & 1 == 1 {
                            rb
                        } else {
                            Fp3::ONE.sub(rb)
                        });
                    }
                    acc = acc.add(pw.mul(eq_v));
                    pw = pw.mul(ri);
                }
            }
            acc
        }
        ClaimSpec::LinearIdx(entries) => {
            let mut acc = Fp3::ZERO;
            for &(idx, coeff) in entries {
                let mut eq_v = Fp3::ONE;
                for (b, &rb) in r_sub.iter().enumerate().take(nbits) {
                    eq_v = eq_v.mul(if (idx >> b) & 1 == 1 {
                        rb
                    } else {
                        Fp3::ONE.sub(rb)
                    });
                }
                acc = acc.add(coeff.mul(eq_v));
            }
            acc
        }
    }
}

// ----------------------------------------------------------------------------- Container verification
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Relation2Claim {
    pub profile_id: [u8; 32],
    pub circuit_root: [u8; 32],
    pub stmt_digest: [u8; 32],
    pub body_used: usize,
    pub c_p: usize,
}

pub fn body_used(desc: &CircuitDesc) -> Result<usize, RejectCode> {
    let g_cnt = desc.group_ns.len();
    let pcs_lay = MultiPcsLayout::new(desc.n_max, desc.queries, desc.group_ns.clone())?;
    let mut n = 64usize
        .checked_add(32usize.checked_mul(g_cnt).ok_or(RejectCode::Length)?)
        .ok_or(RejectCode::Length)?;
    for b in &desc.gkr_batches {
        let gl = MultiGkrLayout::new(b.s, b.m_mask)?;
        let gc = (b.view_refs.len() + 2)
            .checked_mul(24)
            .ok_or(RejectCode::Length)?;
        n = n
            .checked_add(gl.proof_bytes())
            .and_then(|v| v.checked_add(gc))
            .ok_or(RejectCode::Length)?;
    }
    for sc in &desc.sumchecks {
        let sc_b = 24usize
            .checked_add(sc.nv * (sc.deg + 1) * 24)
            .and_then(|v| v.checked_add((sc.view_refs.len() + 1) * 24))
            .ok_or(RejectCode::Length)?;
        n = n.checked_add(sc_b).ok_or(RejectCode::Length)?;
    }
    n = n
        .checked_add(pcs_lay.proof_bytes())
        .ok_or(RejectCode::Length)?;
    Ok(n)
}

/// Normative standalone verifier for `FPN2` Relation 2 (`LLM_INFERENCE_V2`) without public inputs.
pub fn verify_relation2(
    raw: &[u8],
    raw_desc: &[u8],
    policy: &Policy,
) -> Result<Relation2Claim, RejectCode> {
    verify_relation2_with_public(raw, raw_desc, &[], policy)
}

/// Normative standalone verifier for `FPN2` Relation 2 (`LLM_INFERENCE_V2`) with canonical `FPN2PUB\0` public inputs.
pub fn verify_relation2_with_public(
    raw: &[u8],
    raw_desc: &[u8],
    raw_pub: &[u8],
    policy: &Policy,
) -> Result<Relation2Claim, RejectCode> {
    if raw.len() < HEADER_LEN {
        return Err(RejectCode::Length);
    }
    let hdr = Fpn2Header::parse(&raw[..HEADER_LEN])?;
    let prof = lookup_profile(&hdr.profile_id).ok_or(RejectCode::ProfileId)?;
    if let Some(exp) = policy.expected_profile_id {
        if hdr.profile_id != exp {
            return Err(RejectCode::ProfilePinned);
        }
    }
    if prof.relation != Relation::LlmInferenceV2 {
        return Err(RejectCode::ProfileId);
    }
    if prof.security_tier == SecurityTier::Reduced && !policy.allow_reduced {
        return Err(RejectCode::ReducedSecurity);
    }
    if raw.len() != prof.c_p as usize {
        return Err(RejectCode::Length);
    }
    if policy.expected_x_root.is_some() {
        return Err(RejectCode::XRootPinned);
    }

    // Pin-before-decode: authenticate caller's circuit pin AND statement pin BEFORE decoding `raw_desc`!
    let expected_pin = policy
        .expected_circuit_root
        .ok_or(RejectCode::CircuitUnpinned)?;
    let desc_root = circuit_desc_root(raw_desc);
    if desc_root != expected_pin {
        return Err(RejectCode::CircuitPinned);
    }
    let expected_stmt = policy
        .expected_stmt_digest
        .ok_or(RejectCode::StmtUnpinned)?;
    if raw.len() < HEADER_LEN + 64 {
        return Err(RejectCode::Length);
    }
    if raw[HEADER_LEN..HEADER_LEN + 32] != desc_root {
        return Err(RejectCode::CircuitPinned);
    }
    if raw[HEADER_LEN + 32..HEADER_LEN + 64] != expected_stmt {
        return Err(RejectCode::StmtPinned);
    }

    let desc = decode_circuit_desc(raw_desc)?;

    // Enforce minimum query floor under `STANDARD` security tier (v1: 72, v2 unique-decoding: 128)
    let min_q = if desc.version >= DESC_VERSION_V2 {
        MIN_STANDARD_QUERIES_V2
    } else {
        MIN_STANDARD_QUERIES
    };
    if prof.security_tier == SecurityTier::Standard && desc.queries < min_q {
        return Err(RejectCode::ReducedSecurity);
    }

    let used = body_used(&desc)?;
    let body_end = HEADER_LEN.checked_add(used).ok_or(RejectCode::Length)?;
    if body_end > raw.len() {
        return Err(RejectCode::Length);
    }
    if raw[body_end..].iter().any(|&b| b != 0) {
        return Err(RejectCode::Padding);
    }

    let body = &raw[HEADER_LEN..body_end];
    let mut cur = Cur { b: body, off: 0 };

    let mut circuit_root = [0u8; 32];
    circuit_root.copy_from_slice(cur.take(32)?);
    let mut stmt_digest = [0u8; 32];
    stmt_digest.copy_from_slice(cur.take(32)?);

    let g_cnt = desc.group_ns.len();
    let mut group_roots = Vec::with_capacity(g_cnt);
    for _ in 0..g_cnt {
        let mut r = [0u8; 32];
        r.copy_from_slice(cur.take(32)?);
        group_roots.push(r);
    }

    let pub_inputs = if desc.n_public_vals > 0 || desc.n_public_seqs > 0 {
        let pi = decode_public_inputs(raw_pub)?;
        if pi.vals.len() != desc.n_public_vals || pi.seqs.len() != desc.n_public_seqs {
            return Err(RejectCode::StmtPinned);
        }
        pi
    } else {
        if !raw_pub.is_empty() {
            return Err(RejectCode::StmtPinned);
        }
        PublicInputs::default()
    };

    let mut tr = Fpn2Transcript::new(LABEL_V2);
    tr.absorb_bytes(&raw[..HEADER_LEN]);
    tr.absorb_bytes(&circuit_root);
    tr.absorb_bytes(&stmt_digest);
    if desc.n_public_vals > 0 || desc.n_public_seqs > 0 {
        tr.absorb_bytes(raw_pub);
    }

    // Multi-phase commitment absorption and declarative Fiat–Shamir challenge squeezing
    let mut phase_challenges: Vec<Vec<Fp3>> = Vec::with_capacity(desc.phases.len());
    let mut g_off = 0usize;
    for ph in &desc.phases {
        for r in &group_roots[g_off..g_off + ph.n_groups] {
            tr.absorb_bytes(r);
        }
        g_off += ph.n_groups;
        let mut ch = Vec::with_capacity(ph.n_challenges);
        for _ in 0..ph.n_challenges {
            ch.push(tr.squeeze_fp3());
        }
        phase_challenges.push(ch);
    }

    let mut claims: Vec<Vec<GroupClaim>> = (0..g_cnt).map(|_| Vec::new()).collect();

    // ---- 1. Verify all GKR batches (0 Phase-2 commitments)
    if !desc.gkr_batches.is_empty() {
        let gamma_lu = tr.squeeze_fp3();
        let beta_lu = tr.squeeze_fp3();
        for b in &desc.gkr_batches {
            let gl = MultiGkrLayout::new(b.s, b.m_mask)?;
            let gkr_pf = cur.take(gl.proof_bytes())?;
            let ver = verify_multi_gkr(&gl, gkr_pf, &mut tr)?;
            let r_gkr = &ver.r_gkr;

            let gc_start = cur.off;
            let mut view_vals = Vec::with_capacity(b.view_refs.len());
            for vr in &b.view_refs {
                let val = cur.fp3()?;
                let loc = local_point_of(vr, r_gkr);
                let spec = if vr.shift != 0 {
                    ClaimSpec::Sh(loc, vr.shift)
                } else {
                    ClaimSpec::Pt(loc)
                };
                claims[vr.place.group_idx].push(GroupClaim {
                    place: vr.place.clone(),
                    spec,
                    val,
                });
                view_vals.push(val.mul(ind_fixed(&vr.fixed, r_gkr)));
            }

            let mut acc_num = Fp3::ZERO;
            let mut acc_den = Fp3::ZERO;
            let mut sum_blk_ind = Fp3::ZERO;
            for blk in &b.blocks {
                let ind_blk = block_ind_at(blk.offset, blk.nbits, r_gkr);
                sum_blk_ind = sum_blk_ind.add(ind_blk);
                let r_loc = &r_gkr[..blk.nbits];

                let mut fp_eval = Fp3::from_u64(blk.tid);
                let mut bp = beta_lu;
                for &ce in &blk.col_exprs {
                    let cv = eval_ast(&b.arena, ce, r_loc, &[], &view_vals, &phase_challenges, &pub_inputs);
                    fp_eval = fp_eval.add(bp.mul(cv));
                    bp = bp.mul(beta_lu);
                }
                let den_blk = gamma_lu.sub(fp_eval);
                acc_den = acc_den.add(ind_blk.mul(den_blk));

                let n_blk = match blk.num_expr {
                    Some(ne) => eval_ast(&b.arena, ne, r_loc, &[], &view_vals, &phase_challenges, &pub_inputs),
                    None => Fp3::ONE,
                };
                acc_num = acc_num.add(ind_blk.mul(n_blk));
            }

            let val_a = cur.fp3()?;
            let val_d = cur.fp3()?;
            let gc_raw = &body[gc_start..cur.off];

            // Mask contributions:
            //   m < m_mask - 1 : cancelling pairs (+a_m, d_m) / (-a_m, d_m)
            //   m == m_mask - 1: independent zero-numerator denominator blinders (0, d_L) / (0, d_R)
            let half = gl.half();
            let n_l = gl.libra_coeff_count();
            let last = gl.m_mask - 1;
            let mut a_entries = Vec::with_capacity(last);
            let mut d_entries = Vec::with_capacity(gl.m_mask + 1);
            let mut sum_mask_ind = Fp3::ZERO;
            for m in 0..gl.m_mask {
                let il = half - gl.m_mask + m;
                let ir = gl.n_leaves() - gl.m_mask + m;
                let mut el = Fp3::ONE;
                let mut er = Fp3::ONE;
                for (bit, &rb) in r_gkr.iter().enumerate() {
                    el = el.mul(if (il >> bit) & 1 == 1 {
                        rb
                    } else {
                        Fp3::ONE.sub(rb)
                    });
                    er = er.mul(if (ir >> bit) & 1 == 1 {
                        rb
                    } else {
                        Fp3::ONE.sub(rb)
                    });
                }
                if m < last {
                    a_entries.push((n_l + m, el.sub(er)));
                    d_entries.push((n_l + gl.m_mask + m, el.add(er)));
                } else {
                    d_entries.push((n_l + gl.m_mask + m, el));
                    d_entries.push((n_l + m, er));
                }
                sum_mask_ind = sum_mask_ind.add(el.add(er));
            }
            claims[b.aux_place.group_idx].push(GroupClaim {
                place: b.aux_place.clone(),
                spec: ClaimSpec::LinearIdx(a_entries),
                val: val_a,
            });
            claims[b.aux_place.group_idx].push(GroupClaim {
                place: b.aux_place.clone(),
                spec: ClaimSpec::LinearIdx(d_entries),
                val: val_d,
            });

            let unused_ind = Fp3::ONE.sub(sum_blk_ind.add(sum_mask_ind));
            let expect_num = acc_num.add(val_a);
            let expect_den = acc_den.add(unused_ind).add(val_d);
            if expect_num != ver.num_eval || expect_den != ver.den_eval {
                return Err(RejectCode::Gkr);
            }

            for (idx_k, (r_k, &g_r)) in ver
                .layer_points
                .iter()
                .zip(ver.layer_libra_evals.iter())
                .enumerate()
            {
                let k = idx_k + 1;
                let off_l = gl.layer_libra_offset(k);
                let mut entries_k = Vec::with_capacity(4 * k);
                for (i, &ri) in r_k.iter().enumerate() {
                    let r2 = ri.mul(ri);
                    let r3 = r2.mul(ri);
                    entries_k.push((off_l + 4 * i, Fp3::ONE));
                    entries_k.push((off_l + 4 * i + 1, ri));
                    entries_k.push((off_l + 4 * i + 2, r2));
                    entries_k.push((off_l + 4 * i + 3, r3));
                }
                claims[b.aux_place.group_idx].push(GroupClaim {
                    place: b.aux_place.clone(),
                    spec: ClaimSpec::LinearIdx(entries_k),
                    val: g_r,
                });
            }
            tr.absorb_bytes(gc_raw);
        }
    }

    // ---- 2. Verify all Libra-masked Sumchecks
    for sc in &desc.sumchecks {
        let mut r_zc = Vec::with_capacity(sc.nv);
        for _ in 0..sc.nv {
            r_zc.push(tr.squeeze_fp3());
        }
        let mut lambdas = Vec::with_capacity(sc.n_constraints);
        for _ in 0..sc.n_constraints {
            lambdas.push(tr.squeeze_fp3());
        }

        let g_start = cur.off;
        let g_sum = cur.fp3()?;
        let mut g_hdr = Vec::with_capacity(28);
        g_hdr.extend_from_slice(&(sc.nv as u32).to_le_bytes());
        g_hdr.extend_from_slice(&body[g_start..cur.off]);
        tr.absorb_bytes(&g_hdr);
        let rho = tr.squeeze_fp3();

        let mut cl = rho.mul(g_sum);
        let mut r = Vec::with_capacity(sc.nv);
        for _ in 0..sc.nv {
            let rd_start = cur.off;
            let mut vals = Vec::with_capacity(sc.deg + 1);
            for _ in 0..=sc.deg {
                vals.push(cur.fp3()?);
            }
            if vals[0].add(vals[1]) != cl {
                return Err(RejectCode::Sumcheck);
            }
            tr.absorb_bytes(&body[rd_start..cur.off]);
            let a = tr.squeeze_fp3();
            r.push(a);
            cl = lagrange_eval(&vals, a);
        }

        let c_start = cur.off;
        let mut view_vals = Vec::with_capacity(sc.view_refs.len());
        for vr in &sc.view_refs {
            let val = cur.fp3()?;
            let loc = local_point_of(vr, &r);
            let spec = if vr.shift != 0 {
                ClaimSpec::Sh(loc, vr.shift)
            } else {
                ClaimSpec::Pt(loc)
            };
            claims[vr.place.group_idx].push(GroupClaim {
                place: vr.place.clone(),
                spec,
                val,
            });
            view_vals.push(val.mul(ind_fixed(&vr.fixed, &r)));
        }
        let gval = cur.fp3()?;
        claims[sc.mask_place.group_idx].push(GroupClaim {
            place: sc.mask_place.clone(),
            spec: ClaimSpec::Pw(r.clone(), sc.deg),
            val: gval,
        });
        tr.absorb_bytes(&body[c_start..cur.off]);

        let mut lhs = rho.mul(gval);
        for (&ast_id, &lam) in sc.constraints.iter().zip(lambdas.iter()) {
            lhs = lhs.add(lam.mul(eval_ast(&sc.arena, ast_id, &r, &r_zc, &view_vals, &phase_challenges, &pub_inputs)));
        }
        if lhs != cl {
            return Err(RejectCode::Sumcheck);
        }
    }

    // ---- 3. Verify batched multi-size Coset-4 Folded ZK-Basefold opening
    let pcs_lay = MultiPcsLayout::new(desc.n_max, desc.queries, desc.group_ns.clone())?;
    let mut group_mus: Vec<Vec<Fp3>> = Vec::with_capacity(g_cnt);
    let mut group_claims: Vec<Fp3> = Vec::with_capacity(g_cnt);
    for gi in 0..g_cnt {
        let gcl = &claims[gi];
        tr.absorb_bytes(&(gcl.len() as u32).to_le_bytes());
        let mut mus = Vec::with_capacity(gcl.len());
        let mut y_g = Fp3::ZERO;
        for cl in gcl {
            let mu = tr.squeeze_fp3();
            y_g = y_g.add(mu.mul(cl.val));
            mus.push(mu);
        }
        group_mus.push(mus);
        group_claims.push(y_g);
    }

    let pcs_pf = cur.take(pcs_lay.proof_bytes())?;
    debug_assert_eq!(cur.off, body.len());

    verify_multi_open(
        &pcs_lay,
        &group_roots,
        &group_claims,
        |gi, r_ip_g| {
            let gcl = &claims[gi];
            let mus = &group_mus[gi];
            let mut acc = Fp3::ZERO;
            for (cl, &mu) in gcl.iter().zip(mus.iter()) {
                let ind = block_ind_at(cl.place.offset, cl.place.nbits, r_ip_g);
                let loc = eval_claim_weight_mle(cl, &r_ip_g[..cl.place.nbits]);
                acc = acc.add(mu.mul(ind.mul(loc)));
            }
            acc
        },
        pcs_pf,
        &mut tr,
    )?;

    Ok(Relation2Claim {
        profile_id: hdr.profile_id,
        circuit_root,
        stmt_digest,
        body_used: used,
        c_p: prof.c_p as usize,
    })
}
