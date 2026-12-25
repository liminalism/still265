//! Encoder-side Sample Adaptive Offset (SAO) syntax writer and parameter search.
//!
//! Field order/conditions mirror `decode_sao`/`decode_sao_type_idx`/
//! `decode_cabac_tu_bypass` in `bpg-hevc-decode::hevc::ctu`, specialized to:
//! - `slice_addr_rs == 0` (single slice), so `sao_merge_left_flag`/
//!   `sao_merge_up_flag` are written when `x_ctb > 0` / `y_ctb > 0`
//!   respectively. The writer merges when a CTB's final parameters are
//!   identical to its left or upper neighbour.
//! - Monochrome skips chroma components when `slice_sao_chroma == false`.
//! - `sao_type_idx` 0 (off), 1 (band offset), and 2 (edge offset) are supported.
//! - `sao_type_idx` for Cb is decoded once and reused for Cr (per H.265
//!   `decode_sao`), so `SaoInfo::sao_type_idx[1] == SaoInfo::sao_type_idx[2]`
//!   and `SaoInfo::sao_eo_class[1] == SaoInfo::sao_eo_class[2]` are
//!   invariants maintained by [`crate::encoder`]'s SAO decision.

use crate::internal::bpg_bitstream::BitWriter;
use crate::internal::bpg_hevc_decode::hevc::sao::SaoMap;

use crate::cabac::CabacEncoder;
use crate::contexts::{Contexts, ctx};

/// Edge-offset neighbour direction pairs `(dx0, dy0, dx1, dy1)` for each
/// `eo_class`, duplicated from the private `EO_OFFSETS` table in
/// `bpg-hevc-decode::hevc::sao` (eo_class 0=horizontal, 1=vertical,
/// 2=135° diagonal, 3=45° diagonal).
pub const EO_OFFSETS: [(i32, i32, i32, i32); 4] =
    [(-1, 0, 1, 0), (0, -1, 0, 1), (-1, -1, 1, 1), (1, -1, -1, 1)];

/// `sao_offset_abs`'s truncated-unary bound, H.265 7.4.9.3:
/// `(1 << (Min(bitDepth, 10) - 5)) - 1`.
pub fn sao_c_max(bit_depth: u8) -> u32 {
    (1u32 << (bit_depth.min(10) - 5)) - 1
}

/// Scale factor between a coded `sao_offset_abs` and the actual sample-domain
/// offset. Per H.265 7.4.3.3.2 / 7.4.9.3, when `pps_range_extension` is absent
/// (`pps_extension_present_flag == 0`, as written by our PPS),
/// `log2_sao_offset_scale_luma` and `log2_sao_offset_scale_chroma` default to 0,
/// so the multiplier is 1 at all bit depths (8, 10, and 12).
pub fn sao_offset_scale(_bit_depth: u8) -> i32 {
    1
}

/// Per-`edgeIdx` (0..=4) accumulators for one CTB/component/`eo_class`:
/// `sum[edgeIdx]` is `sum(source - reconstruction)` and `count[edgeIdx]` is
/// the number of pixels classified into that category. `edgeIdx == 2`
/// ("no edge") is never populated since its offset is always 0.
#[derive(Default, Clone, Copy)]
pub struct EoStats {
    pub sum: [i64; 5],
    pub count: [u32; 5],
}

/// Per-band accumulators for Band Offset search.
#[derive(Default, Clone, Copy)]
pub struct BoStats {
    pub sum: [i64; 32],
    pub count: [u32; 32],
}

fn offset_reduction(sum: i64, count: u32, applied_offset: i32) -> i64 {
    let off = applied_offset as i64;
    2 * off * sum - count as i64 * off * off
}

/// Bypass bits for `sao_offset_abs` truncated unary with max `c_max`.
#[inline]
pub fn sao_offset_tu_bits(abs_scaled: u32, c_max: u32) -> u32 {
    let v = abs_scaled.min(c_max);
    v + if v < c_max { 1 } else { 0 }
}

/// RD-optimized Edge Offset search: chooses each category offset minimizing
/// `-dist_weight * reduction + lambda * offset_bits`, returning `(offsets, sse_reduction, offset_bits)`.
pub fn eo_offsets_and_rd(
    stats: &EoStats,
    bit_depth: u8,
    lambda: f64,
    dist_weight: f64,
) -> ([i8; 4], i64, u32) {
    let c_max = sao_c_max(bit_depth) as i32;
    let scale = sao_offset_scale(bit_depth);
    let mut offsets = [0i8; 4];
    let mut total_reduction = 0i64;
    let mut total_bits = 0u32;

    const CATS: [(usize, usize, i64); 4] = [(0, 0, 1), (1, 1, 1), (2, 3, -1), (3, 4, -1)];
    for (out_idx, edge_idx, sign) in CATS {
        let count = stats.count[edge_idx];
        let zero_bits = sao_offset_tu_bits(0, c_max as u32);
        let mut best_off = 0i32;
        let mut best_red = 0i64;
        let mut best_bits = zero_bits;
        let mut best_rd = lambda * zero_bits as f64;

        if count > 0 {
            let sum = stats.sum[edge_idx];
            let raw = (sign as f64 * (sum as f64 / count as f64)) / scale as f64;
            let hi = (raw.ceil() as i32).clamp(0, c_max);
            for mag in 1..=hi {
                let applied = (sign * (mag * scale) as i64) as i32;
                let r = offset_reduction(sum, count, applied);
                let b = sao_offset_tu_bits(mag as u32, c_max as u32);
                let rd = -dist_weight * r as f64 + lambda * b as f64;
                if rd < best_rd {
                    best_rd = rd;
                    best_off = mag * scale;
                    best_red = r;
                    best_bits = b;
                }
            }
        }
        offsets[out_idx] = best_off as i8;
        total_reduction += best_red;
        total_bits += best_bits;
    }
    (offsets, total_reduction, total_bits)
}

/// RD-optimized Band Offset search: chooses the best 4 consecutive bands and
/// per-band signed offsets minimizing `-dist_weight * reduction + lambda * offset_bits`.
pub fn bo_offsets_and_rd(
    stats: &BoStats,
    bit_depth: u8,
    lambda: f64,
    dist_weight: f64,
) -> (u8, [i8; 4], i64, u32) {
    let c_max = sao_c_max(bit_depth) as i32;
    let scale = sao_offset_scale(bit_depth);
    let zero_bits = sao_offset_tu_bits(0, c_max as u32);

    // Precompute best RD offset for each of the 32 bands once.
    let mut band_off = [0i8; 32];
    let mut band_red = [0i64; 32];
    let mut band_bits = [zero_bits; 32];
    let mut band_rd = [lambda * zero_bits as f64; 32];

    for band in 0..32usize {
        let count = stats.count[band];
        if count == 0 {
            continue;
        }
        let sum = stats.sum[band];
        let sign = if sum >= 0 { 1i32 } else { -1i32 };
        let raw = (sum.abs() as f64 / count as f64) / scale as f64;
        let hi = (raw.ceil() as i32).clamp(0, c_max);
        for mag in 1..=hi {
            let applied = sign * mag * scale;
            let r = offset_reduction(sum, count, applied);
            // BO codes TU(mag) + 1 sign bit when mag > 0
            let b = sao_offset_tu_bits(mag as u32, c_max as u32) + 1;
            let rd = -dist_weight * r as f64 + lambda * b as f64;
            if rd < band_rd[band] {
                band_rd[band] = rd;
                band_off[band] = applied as i8;
                band_red[band] = r;
                band_bits[band] = b;
            }
        }
    }

    let mut best_pos = 0u8;
    let mut best_offsets = [0i8; 4];
    let mut best_red = 0i64;
    let mut best_bits = 4 * zero_bits;
    let mut best_rd = f64::INFINITY;

    for start in 0..32usize {
        let mut rd = 0.0;
        let mut red = 0i64;
        let mut bits = 0u32;
        let mut offs = [0i8; 4];
        for i in 0..4 {
            let b = (start + i) & 31;
            rd += band_rd[b];
            red += band_red[b];
            bits += band_bits[b];
            offs[i] = band_off[b];
        }
        if rd < best_rd {
            best_rd = rd;
            best_pos = start as u8;
            best_offsets = offs;
            best_red = red;
            best_bits = bits;
        }
    }
    (best_pos, best_offsets, best_red, best_bits)
}

/// Evaluate exact SSE reduction of applying an existing `SaoInfo` component
/// (e.g. from left or up merge neighbor) against already-collected CTB stats.
pub fn eval_sao_component_reduction(
    info: &crate::internal::bpg_hevc_decode::hevc::sao::SaoInfo,
    c_idx: usize,
    bo_stats: &BoStats,
    eo_stats: &[EoStats; 4],
) -> i64 {
    match info.sao_type_idx[c_idx] {
        0 => 0,
        1 => {
            let start = info.sao_band_position[c_idx] as usize;
            let mut red = 0i64;
            for i in 0..4 {
                let off = info.sao_offset_val[c_idx][i] as i32;
                if off != 0 {
                    let b = (start + i) & 31;
                    red += offset_reduction(bo_stats.sum[b], bo_stats.count[b], off);
                }
            }
            red
        }
        2 => {
            let cls = (info.sao_eo_class[c_idx] as usize).min(3);
            let st = &eo_stats[cls];
            const CATS: [(usize, usize, i32); 4] = [(0, 0, 1), (1, 1, 1), (2, 3, -1), (3, 4, -1)];
            let mut red = 0i64;
            for (out_idx, edge_idx, sign) in CATS {
                let mag = info.sao_offset_val[c_idx][out_idx] as i32;
                if mag != 0 {
                    red += offset_reduction(st.sum[edge_idx], st.count[edge_idx], sign * mag);
                }
            }
            red
        }
        _ => 0,
    }
}

/// Given the per-`edgeIdx` statistics for one `eo_class`, choose the offset
/// for each of the four coded categories (`edgeIdx` 0, 1, 3, 4) that
/// minimizes SSE against the source, and return the total SSE reduction
/// across all four categories.
///
/// `sao_offset_val` layout matches `crate::internal::bpg_hevc_decode::hevc::sao::SaoInfo`:
/// `[0]`/`[1]` (categories 1/2, `edgeIdx` 0/1) are applied as positive
/// offsets; `[2]`/`[3]` (categories 3/4, `edgeIdx` 3/4) are stored as
/// non-negative magnitudes but applied as *negative* offsets by
/// `apply_sao_edge`. A category whose best offset doesn't reduce SSE is left
/// at 0 (`sao_offset_abs == 0`, a no-op for that category).
pub fn eo_offsets_and_reduction(stats: &EoStats, bit_depth: u8) -> ([i8; 4], i64) {
    let c_max = sao_c_max(bit_depth) as i32;
    let scale = sao_offset_scale(bit_depth);
    let max_offset = c_max * scale;

    let mut offsets = [0i8; 4];
    let mut reduction = 0i64;

    // (output index into sao_offset_val, edgeIdx, sign applied to the offset)
    const CATS: [(usize, usize, i64); 4] = [(0, 0, 1), (1, 1, 1), (2, 3, -1), (3, 4, -1)];

    for (out_idx, edge_idx, sign) in CATS {
        let count = stats.count[edge_idx];
        if count == 0 {
            continue;
        }
        let mean = stats.sum[edge_idx] as f64 / count as f64;
        let raw = sign as f64 * mean;
        if raw <= 0.0 {
            continue;
        }
        let mut off = raw.round() as i32;
        off = off.clamp(0, max_offset);
        if scale > 1 {
            off = ((off + scale / 2) / scale) * scale;
            off = off.clamp(0, max_offset);
        }
        if off == 0 {
            continue;
        }

        let applied = sign * off as i64;
        let sum = stats.sum[edge_idx];
        let r = offset_reduction(sum, count, applied as i32);
        if r > 0 {
            reduction += r;
            offsets[out_idx] = off as i8;
        }
    }

    (offsets, reduction)
}

/// Choose the best four consecutive SAO bands and signed offsets.
pub fn bo_offsets_and_reduction(stats: &BoStats, bit_depth: u8) -> (u8, [i8; 4], i64) {
    let c_max = sao_c_max(bit_depth) as i32;
    let scale = sao_offset_scale(bit_depth);
    let max_offset = c_max * scale;

    let mut best_pos = 0u8;
    let mut best_offsets = [0i8; 4];
    let mut best_reduction = 0i64;

    for start in 0..32usize {
        let mut offsets = [0i8; 4];
        let mut reduction = 0i64;
        for (i, off_slot) in offsets.iter_mut().enumerate() {
            let band = (start + i) & 31;
            let count = stats.count[band];
            if count == 0 {
                continue;
            }
            let mean = stats.sum[band] as f64 / count as f64;
            let mut off = mean.round() as i32;
            off = off.clamp(-max_offset, max_offset);
            if scale > 1 {
                off = if off >= 0 {
                    ((off + scale / 2) / scale) * scale
                } else {
                    -(((-off + scale / 2) / scale) * scale)
                };
                off = off.clamp(-max_offset, max_offset);
            }
            if off == 0 {
                continue;
            }
            let r = offset_reduction(stats.sum[band], count, off);
            if r > 0 {
                *off_slot = off as i8;
                reduction += r;
            }
        }
        if reduction > best_reduction {
            best_pos = start as u8;
            best_offsets = offsets;
            best_reduction = reduction;
        }
    }

    (best_pos, best_offsets, best_reduction)
}

/// `sao_offset_abs`: truncated unary, bypass-coded (H.265 9.3.3.x via
/// `decode_cabac_tu_bypass`'s encode-side mirror).
fn encode_tu_bypass(enc: &mut CabacEncoder, w: &mut BitWriter, value: u32, c_max: u32) {
    let value = value.min(c_max);
    for _ in 0..value {
        enc.encode_bin_ep(w, 1);
    }
    if value < c_max {
        enc.encode_bin_ep(w, 0);
    }
}

/// `sao_type_idx_luma`/`sao_type_idx_chroma`: one context-coded bin
/// (0 => off), then for non-zero one bypass bin (0 => band offset (1),
/// 1 => edge offset (2)), mirroring `decode_sao_type_idx`.
fn encode_sao_type_idx(
    enc: &mut CabacEncoder,
    w: &mut BitWriter,
    ctxs: &mut Contexts,
    type_idx: u8,
) {
    if type_idx == 0 {
        enc.encode_bin(w, 0, ctxs.get(ctx::SAO_TYPE_IDX));
    } else {
        enc.encode_bin(w, 1, ctxs.get(ctx::SAO_TYPE_IDX));
        enc.encode_bin_ep(w, (type_idx == 2) as u8);
    }
}

/// Write one CTU's `sao()` syntax (H.265 7.3.8.3), mirroring `decode_sao`.
///
/// `sao_map` must already hold the SAO decision for `(x_ctb, y_ctb)`
/// (produced by [`crate::encoder`]'s SAO search), with the invariants
/// documented in the module docs (`sao_type_idx[1] == sao_type_idx[2]`,
/// `sao_eo_class[1] == sao_eo_class[2]`, types limited to 0/1/2).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub fn write_sao(
    enc: &mut CabacEncoder,
    w: &mut BitWriter,
    ctxs: &mut Contexts,
    sao_map: &SaoMap,
    x_ctb: u32,
    y_ctb: u32,
    // Whether the left/above CTB is a legal merge source: it must exist *and*
    // lie in the same tile (and slice) as the current CTB. The decoder only
    // reads `sao_merge_left_flag`/`sao_merge_up_flag` when this holds (H.265
    // 7.3.8.3); emitting the flag at a tile/slice boundary the decoder treats
    // as unavailable desyncs CABAC for the rest of that substream.
    left_merge_avail: bool,
    up_merge_avail: bool,
    slice_sao_luma: bool,
    slice_sao_chroma: bool,
    bit_depth: u8,
) {
    let info = sao_map.get(x_ctb, y_ctb);

    // sao_merge_left_flag / sao_merge_up_flag. Merge is legal when the final
    // parameters are identical to the neighbour; no component syntax follows.
    if left_merge_avail {
        let merge_left = sao_map.get(x_ctb - 1, y_ctb) == info;
        enc.encode_bin(w, merge_left as u8, ctxs.get(ctx::SAO_MERGE_FLAG));
        if merge_left {
            return;
        }
    }
    if up_merge_avail {
        let merge_up = sao_map.get(x_ctb, y_ctb - 1) == info;
        enc.encode_bin(w, merge_up as u8, ctxs.get(ctx::SAO_MERGE_FLAG));
        if merge_up {
            return;
        }
    }

    let c_max = sao_c_max(bit_depth);
    let offset_scale = sao_offset_scale(bit_depth) as u32;

    for c_idx in 0..3usize {
        let should_write = (slice_sao_luma && c_idx == 0) || (slice_sao_chroma && c_idx > 0);
        if !should_write {
            continue;
        }

        // sao_type_idx_chroma is decoded once (c_idx == 1) and reused for
        // c_idx == 2; SaoInfo::sao_type_idx[1] == sao_type_idx[2] by
        // construction, so only c_idx <= 1 codes the type bins.
        if c_idx <= 1 {
            encode_sao_type_idx(enc, w, ctxs, info.sao_type_idx[c_idx]);
        }

        let sao_type_idx = info.sao_type_idx[c_idx];
        if sao_type_idx == 0 {
            continue;
        }
        for &v in &info.sao_offset_val[c_idx] {
            let abs = v.unsigned_abs() as u32 / offset_scale;
            encode_tu_bypass(enc, w, abs, c_max);
        }

        if sao_type_idx == 1 {
            for &v in &info.sao_offset_val[c_idx] {
                if v != 0 {
                    enc.encode_bin_ep(w, (v < 0) as u8);
                }
            }
            enc.encode_bins_ep(w, info.sao_band_position[c_idx] as u32, 5);
        } else {
            // sao_eo_class_chroma is decoded once (c_idx == 1) and reused for
            // c_idx == 2; SaoInfo::sao_eo_class[1] == sao_eo_class[2] by
            // construction, so only c_idx <= 1 codes the class bits.
            if c_idx <= 1 {
                enc.encode_bins_ep(w, info.sao_eo_class[c_idx] as u32, 2);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bo_search_picks_best_consecutive_band_run() {
        let mut stats = BoStats::default();
        stats.sum[9] = 30;
        stats.count[9] = 10;
        stats.sum[10] = -40;
        stats.count[10] = 10;

        let (band_pos, offsets, reduction) = bo_offsets_and_reduction(&stats, 8);

        assert_eq!(band_pos, 7);
        assert_eq!(offsets, [0, 0, 3, -4]);
        assert!(reduction > 0);
    }
}
