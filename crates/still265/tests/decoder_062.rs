//! Focused regression and bit-exactness tests for still265 0.6.2 HEVC decoder fixes.

use still265::internal::bpg_hevc_decode::hevc::DecodedFrame;
use still265::internal::bpg_hevc_decode::hevc::color_convert::{
    upsample_chroma_420, upsample_chroma_422, ycbcr_pixel_to_rgb,
};
use still265::internal::bpg_hevc_decode::hevc::deblock::apply_deblocking_filter_with_tiles;
use still265::internal::bpg_hevc_decode::hevc::params::{TileInfo, parse_pps};
use still265::internal::bpg_hevc_decode::hevc::sao::{
    SaoInfo, SaoMap, apply_sao_threads, apply_sao_with_tiles,
};
use still265::internal::bpg_hevc_decode::hevc::tile::TileGrid;
use still265::internal::bpg_hevc_decode::hevc::transform::{
    DequantParams, add_residual_block, dc_only_idct_value, dequantize, dequantize_dc,
    dequantize_dc_scaled, dequantize_scaled, idct4, idct8, idct16, idct32,
};

// =============================================================================
// 1. 10/12-bit RGB (matrix_coeffs == 0) and YCgCo (matrix_coeffs == 8)
// =============================================================================

#[test]
fn rgb_10bit_and_12bit_white_and_primaries() {
    for &bit_depth in &[10u8, 12u8] {
        let max_v = ((1u32 << bit_depth) - 1) as u16;
        let mut frame = DecodedFrame::with_params_filled(4, 2, bit_depth, 3, 0);
        frame.full_range = true;
        frame.matrix_coeffs = 0; // G/B/R stored in Y/Cb/Cr planes

        // Pixel 0: White (G=max, B=max, R=max) -> (255, 255, 255)
        frame.set_y(0, 0, max_v);
        frame.set_cb(0, 0, max_v);
        frame.set_cr(0, 0, max_v);

        // Pixel 1: Pure Red (R=max, G=0, B=0) -> (255, 0, 0)
        frame.set_cr(1, 0, max_v);

        // Pixel 2: Pure Green (G=max, R=0, B=0) -> (0, 255, 0)
        frame.set_y(2, 0, max_v);

        // Pixel 3: Pure Blue (B=max, R=0, G=0) -> (0, 0, 255)
        frame.set_cb(3, 0, max_v);

        // Pixel (0,1): Black -> (0, 0, 0)
        // Pixel (1,1): Mid-gray -> (~128, 128, 128)
        let mid = max_v / 2;
        frame.set_y(1, 1, mid);
        frame.set_cb(1, 1, mid);
        frame.set_cr(1, 1, mid);

        let rgb = frame.to_rgb();
        assert_eq!(
            &rgb[0..3],
            &[255, 255, 255],
            "bit_depth={bit_depth} RGB white"
        );
        assert_eq!(&rgb[3..6], &[255, 0, 0], "bit_depth={bit_depth} RGB red");
        assert_eq!(&rgb[6..9], &[0, 255, 0], "bit_depth={bit_depth} RGB green");
        assert_eq!(&rgb[9..12], &[0, 0, 255], "bit_depth={bit_depth} RGB blue");
        assert_eq!(&rgb[12..15], &[0, 0, 0], "bit_depth={bit_depth} RGB black");
        assert!(
            (rgb[15] as i32 - 128).abs() <= 1 && rgb[15] == rgb[16] && rgb[16] == rgb[17],
            "bit_depth={bit_depth} RGB mid-gray got {:?}",
            &rgb[15..18]
        );
    }
}

#[test]
fn ycgco_10bit_and_12bit_white_and_limited_range_no_overflow() {
    for &bit_depth in &[10u8, 12u8] {
        let max_v = ((1u32 << bit_depth) - 1) as u16;
        let center = (1u32 << (bit_depth - 1)) as u16;
        let mut frame = DecodedFrame::with_params_filled(4, 2, bit_depth, 3, 0);
        frame.full_range = true;
        frame.matrix_coeffs = 8; // YCgCo

        // Pixel 0: White (Y=max, Cg=center, Co=center) -> (255, 255, 255)
        frame.set_y(0, 0, max_v);
        frame.set_cb(0, 0, center);
        frame.set_cr(0, 0, center);

        // Pixel 1: Black (Y=0, Cg=center, Co=center) -> (0, 0, 0)
        frame.set_y(1, 0, 0);
        frame.set_cb(1, 0, center);
        frame.set_cr(1, 0, center);

        // Pixel 2: Extreme high YCgCo (Y=max, Cg=0, Co=max) — must clamp cleanly to 255 without i32 overflow
        frame.set_y(2, 0, max_v);
        frame.set_cb(2, 0, 0);
        frame.set_cr(2, 0, max_v);

        let rgb = frame.to_rgb();
        assert_eq!(
            &rgb[0..3],
            &[255, 255, 255],
            "bit_depth={bit_depth} YCgCo white"
        );
        assert_eq!(&rgb[3..6], &[0, 0, 0], "bit_depth={bit_depth} YCgCo black");
        assert_eq!(rgb[6], 255, "bit_depth={bit_depth} YCgCo extreme red clamp");

        // Limited range 12-bit extreme test (would overflow i32 without i64 scaling)
        frame.full_range = false;
        let rgb_lim = frame.to_rgb();
        assert_eq!(
            rgb_lim[6], 255,
            "bit_depth={bit_depth} limited-range YCgCo extreme red must clamp to 255"
        );
    }
}

// =============================================================================
// 2. Non-uniform HEVC tile dimensions off-by-one & malformed PPS checks
// =============================================================================

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }
    fn write_bit(&mut self, b: u32) {
        self.cur = (self.cur << 1) | ((b & 1) as u8);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }
    fn write_bits(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            self.write_bit((val >> i) & 1);
        }
    }
    fn write_ue(&mut self, v: u32) {
        let code = v + 1;
        let len = 32 - code.leading_zeros();
        for _ in 0..(len - 1) {
            self.write_bit(0);
        }
        self.write_bits(code, len as u8);
    }
    fn write_se(&mut self, v: i32) {
        let code = if v <= 0 {
            (-v * 2) as u32
        } else {
            (v * 2 - 1) as u32
        };
        self.write_ue(code);
    }
    fn finish(mut self) -> Vec<u8> {
        self.write_bit(1); // rbsp_stop_one_bit
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

#[test]
fn non_uniform_tile_pps_adds_one_and_rejects_malformed() {
    // Build a minimal PPS RBSP with tiles_enabled_flag=1, uniform_spacing_flag=0,
    // 3 tile columns (column_width_minus1 = [0, 2] -> actual widths [1, 3], remainder),
    // 2 tile rows (row_height_minus1 = [1] -> actual height [2], remainder),
    // loop_filter_across_tiles_enabled_flag = 0.
    let mut w = BitWriter::new();
    w.write_ue(0); // pps_id
    w.write_ue(0); // sps_id
    w.write_bit(0); // dependent_slice_segments_enabled_flag
    w.write_bit(0); // output_flag_present_flag
    w.write_bits(0, 3); // num_extra_slice_header_bits
    w.write_bit(0); // sign_data_hiding_enabled_flag
    w.write_bit(0); // cabac_init_present_flag
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_se(0); // init_qp_minus26
    w.write_bit(0); // constrained_intra_pred_flag
    w.write_bit(0); // transform_skip_enabled_flag
    w.write_bit(0); // cu_qp_delta_enabled_flag
    w.write_se(0); // pps_cb_qp_offset
    w.write_se(0); // pps_cr_qp_offset
    w.write_bit(0); // pps_slice_chroma_qp_offsets_present_flag
    w.write_bit(0); // weighted_pred_flag
    w.write_bit(0); // weighted_bipred_flag
    w.write_bit(0); // transquant_bypass_enabled_flag
    w.write_bit(1); // tiles_enabled_flag
    w.write_bit(0); // entropy_coding_sync_enabled_flag
    w.write_ue(2); // num_tile_columns_minus1 = 2 (3 columns)
    w.write_ue(1); // num_tile_rows_minus1 = 1 (2 rows)
    w.write_bit(0); // uniform_spacing_flag = 0
    w.write_ue(0); // column_width_minus1[0] = 0 -> width 1 CTB
    w.write_ue(2); // column_width_minus1[1] = 2 -> width 3 CTBs
    w.write_ue(1); // row_height_minus1[0] = 1 -> height 2 CTBs
    w.write_bit(0); // loop_filter_across_tiles_enabled_flag = 0
    w.write_bit(0); // pps_loop_filter_across_slices_enabled_flag
    w.write_bit(0); // deblocking_filter_control_present_flag
    w.write_bit(0); // pps_scaling_list_data_present_flag
    w.write_bit(0); // lists_modification_present_flag
    w.write_ue(0); // log2_parallel_merge_level_minus2
    w.write_bit(0); // slice_segment_header_extension_present_flag
    let pps_rbsp = w.finish();

    let pps = parse_pps(&pps_rbsp).expect("valid non-uniform tile PPS");
    let ti = pps.tile_info.as_ref().expect("tile_info present");
    assert_eq!(ti.column_widths, vec![1, 3]);
    assert_eq!(ti.row_heights, vec![2]);
    assert!(!ti.loop_filter_across_tiles_enabled_flag);

    // Valid picture: 6x5 CTBs -> columns [1, 3, 2], rows [2, 3].
    let grid = TileGrid::try_from_tile_info(6, 5, ti).expect("valid grid");
    assert_eq!(grid.col_bd, vec![0, 1, 4, 6]);
    assert_eq!(grid.row_bd, vec![0, 2, 5]);

    // Malformed picture where sum >= ctb_width (1 + 3 == 4 >= 4) must return Err, not panic.
    assert!(TileGrid::try_from_tile_info(4, 5, ti).is_err());
    assert!(TileGrid::try_from_tile_info(3, 5, ti).is_err());
    // Malformed picture where sum >= ctb_height (2 >= 2) must return Err, not panic.
    assert!(TileGrid::try_from_tile_info(6, 2, ti).is_err());

    // Malformed TileInfo with zero column width must return Err, not panic.
    let bad_zero = TileInfo {
        num_tile_columns_minus1: 1,
        num_tile_rows_minus1: 0,
        uniform_spacing_flag: false,
        column_widths: vec![0],
        row_heights: vec![],
        loop_filter_across_tiles_enabled_flag: true,
    };
    assert!(TileGrid::try_from_tile_info(4, 4, &bad_zero).is_err());
}

// =============================================================================
// 3. 4:2:2 90°/270° rotation + cropped-frame alpha rotation/mirror
// =============================================================================

#[test]
fn rotate_422_90_and_270_converts_to_444_with_valid_pixels() {
    // 16x8 4:2:2 frame: left half (x < 8) is bright red, right half (x >= 8) is bright blue.
    let mut frame = DecodedFrame::with_params_filled(16, 8, 8, 2, 128);
    frame.full_range = true;
    frame.matrix_coeffs = 6; // BT.601
    for y in 0..8 {
        for x in 0..16 {
            let is_left = x < 8;
            frame.set_y(x, y, if is_left { 76 } else { 29 });
        }
        for cx in 0..8 {
            let is_left = cx < 4;
            frame.set_cb(cx, y, if is_left { 85 } else { 255 });
            frame.set_cr(cx, y, if is_left { 255 } else { 107 });
        }
    }

    let r90 = frame.rotate_90_cw();
    assert_eq!((r90.width, r90.height), (8, 16));
    assert_eq!(r90.chroma_format, 3, "4:2:2 rotated 90° must become 4:4:4");
    assert_eq!(r90.cb_plane.len(), 8 * 16);
    assert_eq!(r90.cr_plane.len(), 8 * 16);
    let rgb90 = r90.to_rgb();
    // After 90° CW, original left half (red) moves to top half (y < 8), right half (blue) to bottom (y >= 8).
    let top_px = &rgb90[(2 * 8 + 4) * 3..(2 * 8 + 4) * 3 + 3];
    let bot_px = &rgb90[(13 * 8 + 4) * 3..(13 * 8 + 4) * 3 + 3];
    assert!(
        top_px[0] > 200 && top_px[2] < 40,
        "90° CW top should be red, got {top_px:?}"
    );
    assert!(
        bot_px[2] > 200 && bot_px[0] < 40,
        "90° CW bottom should be blue, got {bot_px:?}"
    );

    let r270 = frame.rotate_270_cw();
    assert_eq!((r270.width, r270.height), (8, 16));
    assert_eq!(
        r270.chroma_format, 3,
        "4:2:2 rotated 270° must become 4:4:4"
    );
    let rgb270 = r270.to_rgb();
    // After 270° CW (90° CCW), original left half (red) moves to bottom half, right half (blue) to top half.
    let top_px270 = &rgb270[(2 * 8 + 4) * 3..(2 * 8 + 4) * 3 + 3];
    let bot_px270 = &rgb270[(13 * 8 + 4) * 3..(13 * 8 + 4) * 3 + 3];
    assert!(
        top_px270[2] > 200 && top_px270[0] < 40,
        "270° CW top should be blue, got {top_px270:?}"
    );
    assert!(
        bot_px270[0] > 200 && bot_px270[2] < 40,
        "270° CW bottom should be red, got {bot_px270:?}"
    );
}

#[test]
fn cropped_frame_alpha_rotations_and_mirrors_do_not_panic() {
    // Uncropped 16x12, cropped to 10x8 (left=2, right=4, top=2, bottom=2).
    let mut frame = DecodedFrame::with_params_filled(16, 12, 8, 1, 128);
    frame.set_crop(2, 4, 2, 2);
    let cw = frame.cropped_width() as usize;
    let ch = frame.cropped_height() as usize;
    assert_eq!((cw, ch), (10, 8));

    // Alpha plane is cropped size (10*8 = 80), matching HEIC decode_alpha_plane().
    let mut alpha = vec![0u16; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            alpha[y * cw + x] = (y * 10 + x + 1) as u16;
        }
    }
    frame.alpha_plane = Some(alpha);

    // 90° CW: top-left (0,0) alpha=1 moves to top-right (dx=ch-1=7, dy=0) in 8x10 cropped frame.
    let r90 = frame.rotate_90_cw();
    assert_eq!((r90.cropped_width(), r90.cropped_height()), (8, 10));
    let rgba90 = r90.to_rgba();
    assert_eq!(rgba90[7 * 4 + 3], 1);

    // 270° CW: top-left (0,0) alpha=1 moves to bottom-left (dx=0, dy=cw-1=9) in 8x10 cropped frame.
    let r270 = frame.rotate_270_cw();
    assert_eq!((r270.cropped_width(), r270.cropped_height()), (8, 10));
    let rgba270 = r270.to_rgba();
    assert_eq!(rgba270[(9 * 8) * 4 + 3], 1);

    // 180° (both allocating and in-place): top-left (0,0) alpha=1 moves to bottom-right (9, 7).
    let r180 = frame.rotate_180();
    let mut r180_ip = frame.clone();
    r180_ip.rotate_180_in_place();
    assert_eq!(r180.to_rgba(), r180_ip.to_rgba());
    assert_eq!(r180.to_rgba()[(7 * 10 + 9) * 4 + 3], 1);

    // Horizontal mirror (both allocating and in-place): (0,0) alpha=1 -> (9, 0).
    let mh = frame.mirror_horizontal();
    let mut mh_ip = frame.clone();
    mh_ip.mirror_horizontal_in_place();
    assert_eq!(mh.to_rgba(), mh_ip.to_rgba());
    assert_eq!(mh.to_rgba()[9 * 4 + 3], 1);

    // Vertical mirror (both allocating and in-place): (0,0) alpha=1 -> (0, 7).
    let mv = frame.mirror_vertical();
    let mut mv_ip = frame.clone();
    mv_ip.mirror_vertical_in_place();
    assert_eq!(mv.to_rgba(), mv_ip.to_rgba());
    assert_eq!(mv.to_rgba()[(7 * 10) * 4 + 3], 1);
}

// =============================================================================
// 4. AVX2 vs scalar add_residual_block saturation edge cases
// =============================================================================

#[test]
fn add_residual_block_12bit_saturation_no_i16_wraparound() {
    let max_val = 4095i32; // 12-bit
    for &size in &[16usize, 32usize] {
        let mut plane = vec![0u16; size * size];
        let mut residual = vec![0i16; size * size];
        for i in 0..size * size {
            match i % 6 {
                0 => {
                    plane[i] = 4095;
                    residual[i] = 30000; // 4095 + 30000 = 34095 > i16::MAX -> must saturate to 4095, NOT wrap to 0!
                }
                1 => {
                    plane[i] = 4095;
                    residual[i] = i16::MAX;
                }
                2 => {
                    plane[i] = 0;
                    residual[i] = i16::MIN;
                }
                3 => {
                    plane[i] = 4095;
                    residual[i] = i16::MIN;
                }
                4 => {
                    plane[i] = 2000;
                    residual[i] = -2500;
                }
                _ => {
                    plane[i] = 1000;
                    residual[i] = 500;
                }
            }
        }
        let expected: Vec<u16> = plane
            .iter()
            .zip(residual.iter())
            .map(|(&p, &r)| (p as i32 + r as i32).clamp(0, max_val) as u16)
            .collect();

        add_residual_block(&mut plane, size, 0, 0, &residual, size, max_val);
        assert_eq!(plane, expected, "size={size} 12-bit saturation mismatch");
        assert_eq!(plane[0], 4095, "pred=4095, res=30000 must clamp to 4095");
    }
}

// =============================================================================
// 5. loop_filter_across_tiles_enabled_flag == false & SAO 3-row rolling bit-exactness
// =============================================================================

#[test]
fn deblock_and_sao_respect_tile_boundaries() {
    // 128x128 luma with 64x64 CTBs -> 2x2 tiles, boundary at x=64 and y=64.
    let grid = TileGrid::from_sizes(2, 2, &[1, 1], &[1, 1]);

    // Deblocking test: step edge across x=64 (tile boundary) and x=32 (interior).
    let mut frame = DecodedFrame::with_params_filled(128, 128, 8, 0, 100);
    for y in 0..128 {
        for x in 0..128 {
            let val = if x < 32 {
                80
            } else if x < 64 {
                120
            } else {
                160
            };
            frame.set_y(x, y, val);
        }
    }
    for y in (0..128).step_by(32) {
        for x in (0..128).step_by(32) {
            frame.mark_tu_boundary(x, y, 32);
            frame.store_block_qp(x, y, 32, 36);
        }
    }
    apply_deblocking_filter_with_tiles(&mut frame, 0, 0, 0, 0, 1, Some(&grid), 64);
    // Tile boundary at x=64 must NOT be filtered (samples at x=63 and x=64 stay 120 and 160).
    assert_eq!(frame.get_y(63, 16), 120);
    assert_eq!(frame.get_y(64, 16), 160);
    // Interior edge at x=32 MUST be filtered (samples at x=31 and x=32 move toward each other).
    assert!(frame.get_y(31, 16) > 80 && frame.get_y(32, 16) < 120);

    // SAO EO test: horizontal EO (class 0) across x=64 tile boundary must NOT modify x=63 or x=64.
    let mut sao_frame = DecodedFrame::with_params_filled(128, 128, 8, 0, 100);
    for y in 0..128 {
        for x in 0..128 {
            // Alternating valley/peak pattern so EO triggers everywhere if neighbors are available.
            sao_frame.set_y(x, y, if (x & 1) == 0 { 90 } else { 110 });
        }
    }
    let mut sao_map = SaoMap::new(2, 2);
    for ctb_y in 0..2 {
        for ctb_x in 0..2 {
            let info = sao_map.get_mut(ctb_x, ctb_y);
            info.sao_type_idx[0] = 2; // EO
            info.sao_eo_class[0] = 0; // horizontal
            info.sao_offset_val[0] = [5, 5, 5, 5];
        }
    }
    apply_sao_with_tiles(&mut sao_frame, &sao_map, 64, 1, Some(&grid));
    // Pixels right next to vertical tile boundary (x=63, x=64) must remain unmodified!
    assert_eq!(sao_frame.get_y(63, 10), 110);
    assert_eq!(sao_frame.get_y(64, 10), 90);
    // Interior pixels MUST be modified by EO!
    assert_eq!(sao_frame.get_y(10, 10), 95); // valley 90 between 110s -> +5
    assert_eq!(sao_frame.get_y(11, 10), 105); // peak 110 between 90s -> -5
}

#[test]
fn sao_rolling_buffer_matches_full_clone_reference() {
    // 192x192 4:2:0 frame (6x6 CTBs of 32x32) exercising all 4 EO classes + BO + Off,
    // comparing 1-thread and 4-thread rolling-buffer SAO against an independent full-clone reference.
    let w = 192u32;
    let h = 192u32;
    let ctb = 32u32;
    let mut orig = DecodedFrame::with_params_filled(w, h, 10, 1, 0);
    for (i, p) in orig.y_plane.iter_mut().enumerate() {
        *p = ((i * 73 + (i / w as usize) * 19) % 1024) as u16;
    }
    for (i, p) in orig.cb_plane.iter_mut().enumerate() {
        *p = ((i * 41 + 17) % 1024) as u16;
    }
    for (i, p) in orig.cr_plane.iter_mut().enumerate() {
        *p = ((i * 59 + 31) % 1024) as u16;
    }

    let mut sao_map = SaoMap::new(w / ctb, h / ctb);
    for cy in 0..h / ctb {
        for cx in 0..w / ctb {
            let idx = (cy * (w / ctb) + cx) as u8;
            let mut info = SaoInfo::default();
            for c in 0..3 {
                let kind = (idx + c as u8) % 6;
                match kind {
                    0 => info.sao_type_idx[c] = 0,
                    1 => {
                        info.sao_type_idx[c] = 1;
                        info.sao_band_position[c] = (idx * 3) & 31;
                        info.sao_offset_val[c] = [4, -3, 2, -5];
                    }
                    _ => {
                        info.sao_type_idx[c] = 2;
                        info.sao_eo_class[c] = (kind - 2) & 3;
                        info.sao_offset_val[c] = [6, 3, 4, 7];
                    }
                }
            }
            *sao_map.get_mut(cx, cy) = info;
        }
    }

    // Independent reference using full-plane clones.
    let ref_apply = |plane: &[u16], pw: u32, ph: u32, cw: u32, ch: u32, c_idx: usize| -> Vec<u16> {
        const EO: [(i32, i32, i32, i32); 4] =
            [(-1, 0, 1, 0), (0, -1, 0, 1), (-1, -1, 1, 1), (1, -1, -1, 1)];
        let max_v = 1023i32;
        let mut dst = plane.to_vec();
        for ctb_y in 0..h / ctb {
            for ctb_x in 0..w / ctb {
                let s = sao_map.get(ctb_x, ctb_y);
                let x0 = ctb_x * cw;
                let y0 = ctb_y * ch;
                let x1 = (x0 + cw).min(pw);
                let y1 = (y0 + ch).min(ph);
                match s.sao_type_idx[c_idx] {
                    1 => {
                        let mut bt = [0i8; 32];
                        for k in 0..4u8 {
                            bt[((s.sao_band_position[c_idx] + k) & 31) as usize] =
                                s.sao_offset_val[c_idx][k as usize];
                        }
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let i = (y * pw + x) as usize;
                                let v = (plane[i] as i32).min(max_v);
                                let o = bt[(v >> 5) as usize] as i32;
                                if o != 0 {
                                    dst[i] = (v + o).clamp(0, max_v) as u16;
                                }
                            }
                        }
                    }
                    2 => {
                        let (dx0, dy0, dx1, dy1) = EO[s.sao_eo_class[c_idx] as usize & 3];
                        let ot = [
                            s.sao_offset_val[c_idx][0] as i32,
                            s.sao_offset_val[c_idx][1] as i32,
                            0,
                            -(s.sao_offset_val[c_idx][2] as i32),
                            -(s.sao_offset_val[c_idx][3] as i32),
                        ];
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let nx0 = x as i32 + dx0;
                                let ny0 = y as i32 + dy0;
                                let nx1 = x as i32 + dx1;
                                let ny1 = y as i32 + dy1;
                                if nx0 < 0
                                    || nx0 >= pw as i32
                                    || ny0 < 0
                                    || ny0 >= ph as i32
                                    || nx1 < 0
                                    || nx1 >= pw as i32
                                    || ny1 < 0
                                    || ny1 >= ph as i32
                                {
                                    continue;
                                }
                                let i = (y * pw + x) as usize;
                                let v = plane[i] as i32;
                                let n0 = plane[(ny0 as u32 * pw + nx0 as u32) as usize] as i32;
                                let n1 = plane[(ny1 as u32 * pw + nx1 as u32) as usize] as i32;
                                let o = ot[(2 + (v - n0).signum() + (v - n1).signum()) as usize];
                                if o != 0 {
                                    dst[i] = (v + o).clamp(0, max_v) as u16;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        dst
    };

    let want_y = ref_apply(&orig.y_plane, w, h, ctb, ctb, 0);
    let want_cb = ref_apply(&orig.cb_plane, w / 2, h / 2, ctb / 2, ctb / 2, 1);
    let want_cr = ref_apply(&orig.cr_plane, w / 2, h / 2, ctb / 2, ctb / 2, 2);

    let mut f1 = orig.clone();
    apply_sao_threads(&mut f1, &sao_map, ctb, 1);
    assert_eq!(f1.y_plane, want_y, "1-thread rolling SAO luma mismatch");
    assert_eq!(f1.cb_plane, want_cb, "1-thread rolling SAO Cb mismatch");
    assert_eq!(f1.cr_plane, want_cr, "1-thread rolling SAO Cr mismatch");

    let mut f4 = orig;
    apply_sao_threads(&mut f4, &sao_map, ctb, 4);
    assert_eq!(f4.y_plane, want_y, "4-thread rolling SAO luma mismatch");
    assert_eq!(f4.cb_plane, want_cb, "4-thread rolling SAO Cb mismatch");
    assert_eq!(f4.cr_plane, want_cr, "4-thread rolling SAO Cr mismatch");
}

// =============================================================================
// 6. Streaming Lanczos + SIMD YCbCr->RGB bit-exactness vs scalar reference
// =============================================================================

#[test]
fn streaming_lanczos_and_simd_ycbcr_bit_exact_with_reference() {
    let cases: &[(u32, u32, u8, u8, u32, u32, u32, u32)] = &[
        (3, 3, 1, 8, 0, 0, 0, 0),
        (7, 5, 1, 8, 0, 0, 0, 0),
        (16, 12, 1, 8, 1, 1, 1, 1),
        (65, 37, 1, 8, 3, 2, 1, 2),
        (131, 40, 1, 10, 5, 4, 2, 2),
        (67, 20, 2, 8, 3, 2, 1, 1),
        (80, 16, 2, 12, 0, 0, 0, 0),
    ];

    for &(w, h, chroma_fmt, bit_depth, cl, cr, ct, cb) in cases {
        let shift = bit_depth - 8;
        let max_v = (1u32 << bit_depth) - 1;
        let mut frame = DecodedFrame::with_params_filled(w, h, bit_depth, chroma_fmt, 0);
        frame.set_crop(cl, cr, ct, cb);
        for (i, p) in frame.y_plane.iter_mut().enumerate() {
            *p = (((i * 53 + 17) as u32) % (max_v + 1)) as u16;
        }
        for (i, p) in frame.cb_plane.iter_mut().enumerate() {
            *p = (((i * 29 + 7) as u32) % (max_v + 1)) as u16;
        }
        for (i, p) in frame.cr_plane.iter_mut().enumerate() {
            *p = (((i * 61 + 11) as u32) % (max_v + 1)) as u16;
        }

        let w2 = (w as usize).div_ceil(2);
        let h2 = if chroma_fmt == 1 {
            (h as usize).div_ceil(2)
        } else {
            h as usize
        };
        let c_stride = frame.c_stride();
        let (ref_cb, ref_cr) = if chroma_fmt == 1 {
            (
                upsample_chroma_420(
                    &frame.cb_plane,
                    w2,
                    h2,
                    c_stride,
                    w as usize,
                    h as usize,
                    shift as u32,
                ),
                upsample_chroma_420(
                    &frame.cr_plane,
                    w2,
                    h2,
                    c_stride,
                    w as usize,
                    h as usize,
                    shift as u32,
                ),
            )
        } else {
            (
                upsample_chroma_422(
                    &frame.cb_plane,
                    w2,
                    h2,
                    c_stride,
                    w as usize,
                    h as usize,
                    shift as u32,
                ),
                upsample_chroma_422(
                    &frame.cr_plane,
                    w2,
                    h2,
                    c_stride,
                    w as usize,
                    h as usize,
                    shift as u32,
                ),
            )
        };

        for &full_range in &[false, true] {
            for &mc in &[1u8, 6u8, 9u8] {
                frame.full_range = full_range;
                frame.matrix_coeffs = mc;

                let got = frame.to_rgb();
                let mut want = Vec::with_capacity(got.len());
                for y in ct..(h - cb) {
                    for x in cl..(w - cr) {
                        let idx = (y * w + x) as usize;
                        let yv = (frame.y_plane[idx] >> shift) as i32;
                        let (r, g, b) = ycbcr_pixel_to_rgb(
                            yv,
                            ref_cb[idx] as i32,
                            ref_cr[idx] as i32,
                            full_range,
                            mc,
                        );
                        want.push(r);
                        want.push(g);
                        want.push(b);
                    }
                }
                assert_eq!(
                    got, want,
                    "bit-exact mismatch for {w}x{h} fmt={chroma_fmt} bd={bit_depth} fr={full_range} mc={mc}"
                );
            }
        }
    }
}

// =============================================================================
// 7. DC-only IDCT & DC-only dequant bit-exactness vs full transforms
// =============================================================================

#[test]
fn dc_only_idct_matches_full_idct_all_sizes_and_bit_depths() {
    let dc_vals: &[i16] = &[
        i16::MIN,
        -32767,
        -12345,
        -1024,
        -65,
        -64,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        64,
        65,
        1024,
        12345,
        i16::MAX,
    ];

    for &bit_depth in &[8u8, 10u8, 12u8] {
        for &dc in dc_vals {
            let expected = dc_only_idct_value(dc, bit_depth);

            // 4x4
            let mut c4 = [0i16; 16];
            c4[0] = dc;
            let mut out4 = [0i16; 16];
            idct4(&c4, &mut out4, bit_depth);
            assert!(
                out4.iter().all(|&v| v == expected),
                "idct4 bd={bit_depth} dc={dc}: expected {expected}, got {:?}",
                out4[0]
            );

            // 8x8
            let mut c8 = [0i16; 64];
            c8[0] = dc;
            let mut out8 = [0i16; 64];
            idct8(&c8, &mut out8, bit_depth);
            assert!(
                out8.iter().all(|&v| v == expected),
                "idct8 bd={bit_depth} dc={dc}: expected {expected}, got {:?}",
                out8[0]
            );

            // 16x16
            let mut c16 = [0i16; 256];
            c16[0] = dc;
            let mut out16 = [0i16; 256];
            idct16(&c16, &mut out16, bit_depth);
            assert!(
                out16.iter().all(|&v| v == expected),
                "idct16 bd={bit_depth} dc={dc}: expected {expected}, got {:?}",
                out16[0]
            );

            // 32x32
            let mut c32 = [0i16; 1024];
            c32[0] = dc;
            let mut out32 = [0i16; 1024];
            idct32(&c32, &mut out32, bit_depth);
            assert!(
                out32.iter().all(|&v| v == expected),
                "idct32 bd={bit_depth} dc={dc}: expected {expected}, got {:?}",
                out32[0]
            );
        }
    }
}

#[test]
fn dc_only_dequant_matches_block_dequant() {
    for &bit_depth in &[8u8, 10u8, 12u8] {
        for log2_tr_size in 2..=5u8 {
            for qp in (0..=51).step_by(3) {
                let params = DequantParams {
                    qp,
                    bit_depth,
                    log2_tr_size,
                };
                for &lvl in &[-100i16, -7, -1, 1, 7, 100] {
                    let mut block = [0i16; 16];
                    block[0] = lvl;
                    dequantize(&mut block, params);
                    assert_eq!(dequantize_dc(lvl, params), block[0]);

                    let mut scaled_block = [0i16; 16];
                    scaled_block[0] = lvl;
                    let mat = [23u8; 16];
                    dequantize_scaled(&mut scaled_block, params, &mat);
                    assert_eq!(dequantize_dc_scaled(lvl, params, 23), scaled_block[0]);
                }
            }
        }
    }
    // 12-bit high effective QP (qp=75) + large DC level must not overflow i32.
    let params12 = DequantParams {
        qp: 75,
        bit_depth: 12,
        log2_tr_size: 2,
    };
    assert_eq!(dequantize_dc(10_000, params12), 32767);
    assert_eq!(dequantize_dc(-10_000, params12), -32768);
    assert_eq!(dequantize_dc_scaled(10_000, params12, 255), 32767);
}

#[test]
fn limited_range_bt709_extreme_ycbcr_no_i32_overflow() {
    // Regression: BT.709 limited-range with Y=255, Cb=255 exceeded i32::MAX at
    // 22-bit fixed-point precision and wrapped to blue=0.
    let mut frame = DecodedFrame::with_params_filled(16, 16, 8, 3, 255);
    frame.full_range = false;
    frame.matrix_coeffs = 1; // BT.709
    frame.cb_plane.fill(255);
    frame.cr_plane.fill(255);
    let rgb = frame.to_rgb();
    for px in rgb.chunks_exact(3) {
        // Y=255, Cb=255, Cr=255 in BT.709 limited-range is saturated bright
        // magenta (R=255, G=184, B=255); previously B wrapped to 0.
        assert_eq!(
            px,
            &[255, 184, 255],
            "limited-range extreme YCbCr overflowed"
        );
    }
}

#[test]
fn decoded_frame_retains_loop_filter_maps_for_direct_hevc_callers() {
    use still265::{ColorSpace, DecoderConfig, Effort, Image, RustStillHevcEncoder, encode_bpg};

    let w = 64u32;
    let h = 64u32;
    let rgb = vec![128u8; (w * h * 3) as usize];
    let img = Image::from_rgb8(&rgb, w, h, ColorSpace::YCbCr, false, 8);
    let enc = RustStillHevcEncoder::new(Effort::Fast);
    let bpg = encode_bpg(img, &enc, 28).expect("encode BPG");
    let frame = DecoderConfig::default()
        .decode_to_frame(&bpg)
        .expect("decode_to_frame");
    assert_eq!(frame.deblock_stride, frame.width / 4);
    assert!(!frame.deblock_flags.is_empty());
    assert!(!frame.qp_map.is_empty());
}
