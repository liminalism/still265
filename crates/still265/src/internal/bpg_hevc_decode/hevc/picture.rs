//! Decoded frame representation

use alloc::vec;
use alloc::vec::Vec;

use super::color_convert;

/// Sentinel value for uninitialized pixels.
/// Used during decoding to distinguish decoded samples from uninitialized ones
/// for reference sample availability (H.265 8.4.4.2.2).
pub const UNINIT_SAMPLE: u16 = u16::MAX;

/// Deblocking edge flags per 4x4 block
pub const DEBLOCK_FLAG_VERT: u8 = 1;
/// Horizontal edge flag
pub const DEBLOCK_FLAG_HORIZ: u8 = 2;

/// Decoded video frame
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    /// Width in pixels (full frame, before cropping)
    pub width: u32,
    /// Height in pixels (full frame, before cropping)
    pub height: u32,
    /// Luma (Y) plane
    pub y_plane: Vec<u16>,
    /// Cb chroma plane (half resolution for 4:2:0)
    pub cb_plane: Vec<u16>,
    /// Cr chroma plane (half resolution for 4:2:0)
    pub cr_plane: Vec<u16>,
    /// Bit depth
    pub bit_depth: u8,
    /// Chroma format (1=4:2:0, 2=4:2:2, 3=4:4:4)
    pub chroma_format: u8,
    /// Conformance window left offset (in luma samples)
    pub crop_left: u32,
    /// Conformance window right offset (in luma samples)
    pub crop_right: u32,
    /// Conformance window top offset (in luma samples)
    pub crop_top: u32,
    /// Conformance window bottom offset (in luma samples)
    pub crop_bottom: u32,
    /// Deblocking edge flags at 4x4 block granularity
    /// Bit 0 = vertical edge, Bit 1 = horizontal edge
    pub deblock_flags: Vec<u8>,
    /// Stride for deblock_flags (width / 4)
    pub deblock_stride: u32,
    /// QP map at 4x4 block granularity (for deblocking)
    pub qp_map: Vec<i8>,
    /// Alpha plane (optional, from auxiliary alpha image)
    pub alpha_plane: Option<Vec<u16>>,
    /// Video full range flag (from SPS VUI). true = full \[0,255\], false = limited \[16,235\]
    pub full_range: bool,
    /// Matrix coefficients (from SPS VUI). 1=BT.709, 5/6=BT.601, 9=BT.2020, 2=unspecified
    pub matrix_coeffs: u8,
}

impl DecodedFrame {
    /// Release decode-only loop-filter scratch maps (`deblock_flags`, `qp_map`)
    /// before allocating interleaved RGB output buffers in container decoders
    /// that do not return `DecodedFrame` directly to callers.
    pub(crate) fn release_filter_scratch(&mut self) {
        self.deblock_flags = Vec::new();
        self.deblock_stride = 0;
        self.qp_map = Vec::new();
    }

    /// Create a new frame buffer
    ///
    /// # Panics
    /// Panics if width * height overflows u32.
    pub fn new(width: u32, height: u32) -> Self {
        let luma_size = width
            .checked_mul(height)
            .expect("frame dimensions overflow") as usize;
        // Assume 4:2:0 chroma subsampling
        let chroma_width = width.div_ceil(2);
        let chroma_height = height.div_ceil(2);
        let chroma_size = (chroma_width * chroma_height) as usize;
        let deblock_stride = width.div_ceil(4);
        let deblock_height = height.div_ceil(4);
        let deblock_size = (deblock_stride * deblock_height) as usize;

        Self {
            width,
            height,
            y_plane: vec![UNINIT_SAMPLE; luma_size],
            cb_plane: vec![UNINIT_SAMPLE; chroma_size],
            cr_plane: vec![UNINIT_SAMPLE; chroma_size],
            bit_depth: 8,
            chroma_format: 1, // 4:2:0
            crop_left: 0,
            crop_right: 0,
            crop_top: 0,
            crop_bottom: 0,
            deblock_flags: vec![0; deblock_size],
            deblock_stride,
            qp_map: vec![0; deblock_size],
            alpha_plane: None,
            full_range: false,
            matrix_coeffs: 2,
        }
    }

    /// Create a frame with specific parameters
    ///
    /// # Panics
    /// Panics if width * height overflows u32.
    pub fn with_params(width: u32, height: u32, bit_depth: u8, chroma_format: u8) -> Self {
        Self::with_params_filled(width, height, bit_depth, chroma_format, UNINIT_SAMPLE)
    }

    /// Like [`Self::with_params`], but reconstruction samples start at
    /// `fill`. Passing `0` yields lazily-zeroed allocations, so untouched
    /// regions cost neither fill time nor physical pages — useful for
    /// buffers whose every read position is written first (e.g. encoder WPP
    /// worker frames).
    ///
    /// # Panics
    /// Panics if width * height overflows u32.
    pub fn with_params_filled(
        width: u32,
        height: u32,
        bit_depth: u8,
        chroma_format: u8,
        fill: u16,
    ) -> Self {
        let luma_size = width
            .checked_mul(height)
            .expect("frame dimensions overflow") as usize;

        let (chroma_width, chroma_height) = match chroma_format {
            0 => (0, 0),                                  // Monochrome
            1 => (width.div_ceil(2), height.div_ceil(2)), // 4:2:0
            2 => (width.div_ceil(2), height),             // 4:2:2
            3 => (width, height),                         // 4:4:4
            _ => (width.div_ceil(2), height.div_ceil(2)),
        };

        let chroma_size = (chroma_width * chroma_height) as usize;

        let deblock_stride = width.div_ceil(4);
        let deblock_height = height.div_ceil(4);
        let deblock_size = (deblock_stride * deblock_height) as usize;

        Self {
            width,
            height,
            y_plane: vec![fill; luma_size],
            cb_plane: vec![fill; chroma_size],
            cr_plane: vec![fill; chroma_size],
            bit_depth,
            chroma_format,
            crop_left: 0,
            crop_right: 0,
            crop_top: 0,
            crop_bottom: 0,
            deblock_flags: vec![0; deblock_size],
            deblock_stride,
            qp_map: vec![0; deblock_size],
            alpha_plane: None,
            full_range: false,
            matrix_coeffs: 2,
        }
    }

    /// Mark a vertical TU/CU boundary at luma position (x, y) with given size
    pub fn mark_tu_boundary(&mut self, x: u32, y: u32, size: u32) {
        let bx = x / 4;
        let by = y / 4;
        let bs = size / 4;

        // Mark vertical edge at x (left edge of TU)
        if x > 0 {
            for j in 0..bs {
                let idx = ((by + j) * self.deblock_stride + bx) as usize;
                if idx < self.deblock_flags.len() {
                    self.deblock_flags[idx] |= DEBLOCK_FLAG_VERT;
                }
            }
        }

        // Mark horizontal edge at y (top edge of TU)
        if y > 0 {
            for i in 0..bs {
                let idx = (by * self.deblock_stride + bx + i) as usize;
                if idx < self.deblock_flags.len() {
                    self.deblock_flags[idx] |= DEBLOCK_FLAG_HORIZ;
                }
            }
        }
    }

    /// Store QP for a block region at 4x4 granularity
    pub fn store_block_qp(&mut self, x: u32, y: u32, size: u32, qp: i8) {
        let bx = x / 4;
        let by = y / 4;
        let bs = size / 4;
        for j in 0..bs {
            for i in 0..bs {
                let idx = ((by + j) * self.deblock_stride + bx + i) as usize;
                if idx < self.qp_map.len() {
                    self.qp_map[idx] = qp;
                }
            }
        }
    }

    /// Set conformance window cropping
    pub fn set_crop(&mut self, left: u32, right: u32, top: u32, bottom: u32) {
        self.crop_left = left;
        self.crop_right = right;
        self.crop_top = top;
        self.crop_bottom = bottom;
    }

    /// Get cropped width
    pub fn cropped_width(&self) -> u32 {
        self.width - self.crop_left - self.crop_right
    }

    /// Get cropped height
    pub fn cropped_height(&self) -> u32 {
        self.height - self.crop_top - self.crop_bottom
    }

    /// Get luma stride (width)
    pub fn y_stride(&self) -> usize {
        self.width as usize
    }

    /// Get chroma stride
    pub fn c_stride(&self) -> usize {
        match self.chroma_format {
            0 => 0,
            1 | 2 => self.width.div_ceil(2) as usize,
            3 => self.width as usize,
            _ => self.width.div_ceil(2) as usize,
        }
    }

    /// Chroma subsampling factors `(SubWidthC, SubHeightC)` for this frame's
    /// chroma format (4:2:0 -> (2,2), 4:2:2 -> (2,1), 4:4:4/mono -> (1,1)).
    pub fn chroma_subsampling(&self) -> (u32, u32) {
        match self.chroma_format {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1), // 4:4:4 and monochrome/fallback
        }
    }

    /// Dimensions of the component plane `c_idx` (0 = luma) in samples. Chroma
    /// planes use ceil division so odd luma sizes round up, matching
    /// `with_params`' allocation.
    pub fn component_dims(&self, c_idx: u8) -> (u32, u32) {
        if c_idx == 0 || self.chroma_format == 0 {
            (self.width, self.height)
        } else {
            let (sw, sh) = self.chroma_subsampling();
            (self.width.div_ceil(sw), self.height.div_ceil(sh))
        }
    }

    /// Fill one cropped output row of upsampled `(cb_row, cr_row)` using tiny
    /// caller-owned scratch buffers (`vtmp_cb`, `vtmp_cr` of length `w2`) instead
    /// of materializing full-resolution chroma planes.
    #[allow(clippy::too_many_arguments)]
    fn fill_chroma_row(
        &self,
        y: usize,
        x_start: usize,
        cw: usize,
        sample_shift: u32,
        max_sample: i32,
        neutral: i32,
        vtmp_cb: &mut [i32],
        vtmp_cr: &mut [i32],
        cb_row: &mut [i32],
        cr_row: &mut [i32],
    ) {
        match self.chroma_format {
            0 => {
                cb_row[..cw].fill(neutral);
                cr_row[..cw].fill(neutral);
            }
            1 => {
                let c_stride = self.c_stride();
                let w2 = (self.width as usize).div_ceil(2);
                let h2 = (self.height as usize).div_ceil(2);
                color_convert::lanczos_420_vertical_row(
                    &self.cb_plane,
                    w2,
                    h2,
                    c_stride,
                    y,
                    sample_shift,
                    vtmp_cb,
                );
                color_convert::lanczos_420_vertical_row(
                    &self.cr_plane,
                    w2,
                    h2,
                    c_stride,
                    y,
                    sample_shift,
                    vtmp_cr,
                );
                color_convert::lanczos_horizontal_row_i32::<2048, 12>(
                    &vtmp_cb[..w2],
                    x_start,
                    cw,
                    max_sample,
                    neutral,
                    cb_row,
                );
                color_convert::lanczos_horizontal_row_i32::<2048, 12>(
                    &vtmp_cr[..w2],
                    x_start,
                    cw,
                    max_sample,
                    neutral,
                    cr_row,
                );
            }
            2 => {
                let c_stride = self.c_stride();
                let w2 = (self.width as usize).div_ceil(2);
                let h = self.height as usize;
                let sy = y.min(h.saturating_sub(1));
                let srow = sy * c_stride;
                if w2 > 0 && srow + w2 <= self.cb_plane.len() && srow + w2 <= self.cr_plane.len() {
                    if sample_shift == 0 {
                        for (dst, &s) in vtmp_cb[..w2]
                            .iter_mut()
                            .zip(&self.cb_plane[srow..srow + w2])
                        {
                            *dst = s as i32;
                        }
                        for (dst, &s) in vtmp_cr[..w2]
                            .iter_mut()
                            .zip(&self.cr_plane[srow..srow + w2])
                        {
                            *dst = s as i32;
                        }
                    } else {
                        for (dst, &s) in vtmp_cb[..w2]
                            .iter_mut()
                            .zip(&self.cb_plane[srow..srow + w2])
                        {
                            *dst = (s >> sample_shift) as i32;
                        }
                        for (dst, &s) in vtmp_cr[..w2]
                            .iter_mut()
                            .zip(&self.cr_plane[srow..srow + w2])
                        {
                            *dst = (s >> sample_shift) as i32;
                        }
                    }
                    color_convert::lanczos_horizontal_row_i32::<32, 6>(
                        &vtmp_cb[..w2],
                        x_start,
                        cw,
                        max_sample,
                        neutral,
                        cb_row,
                    );
                    color_convert::lanczos_horizontal_row_i32::<32, 6>(
                        &vtmp_cr[..w2],
                        x_start,
                        cw,
                        max_sample,
                        neutral,
                        cr_row,
                    );
                } else {
                    cb_row[..cw].fill(neutral);
                    cr_row[..cw].fill(neutral);
                }
            }
            3 => {
                let w = self.width as usize;
                let base = y * w + x_start;
                if base + cw <= self.cb_plane.len() && base + cw <= self.cr_plane.len() {
                    if sample_shift == 0 {
                        for (dst, &s) in
                            cb_row[..cw].iter_mut().zip(&self.cb_plane[base..base + cw])
                        {
                            *dst = s as i32;
                        }
                        for (dst, &s) in
                            cr_row[..cw].iter_mut().zip(&self.cr_plane[base..base + cw])
                        {
                            *dst = s as i32;
                        }
                    } else {
                        for (dst, &s) in
                            cb_row[..cw].iter_mut().zip(&self.cb_plane[base..base + cw])
                        {
                            *dst = (s >> sample_shift) as i32;
                        }
                        for (dst, &s) in
                            cr_row[..cw].iter_mut().zip(&self.cr_plane[base..base + cw])
                        {
                            *dst = (s >> sample_shift) as i32;
                        }
                    }
                } else {
                    cb_row[..cw].fill(neutral);
                    cr_row[..cw].fill(neutral);
                }
            }
            _ => {
                cb_row[..cw].fill(neutral);
                cr_row[..cw].fill(neutral);
            }
        }
    }

    /// Render the cropped picture as interleaved 8-bit `[Y, Cb, Cr]` at full
    /// 4:4:4 resolution (chroma Lanczos-upsampled, bit-exact with the RGB path),
    /// **without** any YCbCr→RGB conversion. This is the color-space-preserving
    /// path for re-encoding to JPEG: when the frame is BT.601 full-range 8-bit,
    /// these samples can be written straight into a JFIF JPEG. The stored planes
    /// are not mutated. Monochrome frames get neutral chroma (128).
    pub fn to_ycbcr444_8bit(&self) -> Vec<u8> {
        let shift = self.bit_depth - 8;
        let w = self.width as usize;
        let cw = self.cropped_width() as usize;
        let ch = self.cropped_height() as usize;
        let mut out = vec![0u8; cw * ch * 3];
        let y_start = self.crop_top as usize;
        let x_start = self.crop_left as usize;
        let w2 = if matches!(self.chroma_format, 1 | 2) {
            w.div_ceil(2)
        } else {
            0
        };
        color_convert::for_each_row_band(&mut out, cw * 3, |start_row, band| {
            let mut vtmp_cb = vec![0i32; w2];
            let mut vtmp_cr = vec![0i32; w2];
            let mut cb_row = vec![128i32; cw];
            let mut cr_row = vec![128i32; cw];
            for (local_row, out_row) in band.chunks_mut(cw * 3).enumerate() {
                let y = y_start + start_row + local_row;
                if self.chroma_format != 0 {
                    self.fill_chroma_row(
                        y,
                        x_start,
                        cw,
                        shift as u32,
                        255,
                        128,
                        &mut vtmp_cb,
                        &mut vtmp_cr,
                        &mut cb_row,
                        &mut cr_row,
                    );
                }
                let y_slice = &self.y_plane[y * w + x_start..y * w + x_start + cw];
                let mut off = 0usize;
                for col in 0..cw {
                    out_row[off] = (y_slice[col] >> shift).min(255) as u8;
                    out_row[off + 1] = cb_row[col].clamp(0, 255) as u8;
                    out_row[off + 2] = cr_row[col].clamp(0, 255) as u8;
                    off += 3;
                }
            }
        });
        out
    }

    /// Render the cropped luma plane as 8-bit grayscale (`cropped_width *
    /// cropped_height` bytes), for writing monochrome frames to JPEG without
    /// going through RGB.
    pub fn to_luma8(&self) -> Vec<u8> {
        let shift = self.bit_depth - 8;
        let w = self.width as usize;
        let cw = self.cropped_width() as usize;
        let ch = self.cropped_height() as usize;
        let mut out = vec![0u8; cw * ch];
        let mut off = 0usize;
        for y in self.crop_top..(self.height - self.crop_bottom) {
            for x in self.crop_left..(self.width - self.crop_right) {
                let idx = y as usize * w + x as usize;
                out[off] = (self.y_plane[idx] >> shift).min(255) as u8;
                off += 1;
            }
        }
        out
    }

    /// Like [`to_luma8`] but expands a limited-range luma plane to full range
    /// (JFIF expects full-range luma). For full-range 8-bit input it equals
    /// [`to_luma8`]. Used for the grayscale JPEG path so non-full-range mono
    /// frames keep correct tones without an RGB conversion.
    pub fn to_luma8_jfif(&self) -> Vec<u8> {
        let w = self.width as usize;
        let cw = self.cropped_width() as usize;
        let ch = self.cropped_height() as usize;
        let scale = color_convert::ComponentScale::new(self.bit_depth, self.full_range);
        let mut out = vec![0u8; cw * ch];
        let mut off = 0usize;
        for y in self.crop_top..(self.height - self.crop_bottom) {
            for x in self.crop_left..(self.width - self.crop_right) {
                let idx = y as usize * w + x as usize;
                out[off] = scale.scale(self.y_plane[idx] as i32);
                off += 1;
            }
        }
        out
    }

    /// Render the cropped picture as interleaved 8-bit `[Y, Cb, Cr]` transcoded
    /// to **JFIF (BT.601 full-range)** YCbCr — the baseline JPEG color space —
    /// for sources that are not already BT.601 full-range (BT.709/BT.2020 or
    /// limited range). Chroma is Lanczos-upsampled to 4:4:4 first, then each
    /// pixel is converted in the YCbCr domain via
    /// [`color_convert::transcode_to_jfif_ycbcr`]; no clamped RGB image is ever
    /// formed. Only valid when `is_ycbcr_matrix(self.matrix_coeffs)`.
    pub fn to_jfif_ycbcr444_8bit(&self) -> Vec<u8> {
        let shift = self.bit_depth - 8;
        let w = self.width as usize;
        let cw = self.cropped_width() as usize;
        let ch = self.cropped_height() as usize;
        let mc = self.matrix_coeffs;
        let fr = self.full_range;
        let y_start = self.crop_top as usize;
        let x_start = self.crop_left as usize;
        let w2 = if matches!(self.chroma_format, 1 | 2) {
            w.div_ceil(2)
        } else {
            0
        };
        let mut out = vec![0u8; cw * ch * 3];
        color_convert::for_each_row_band(&mut out, cw * 3, |start_row, band| {
            let mut vtmp_cb = vec![0i32; w2];
            let mut vtmp_cr = vec![0i32; w2];
            let mut cb_row = vec![128i32; cw];
            let mut cr_row = vec![128i32; cw];
            for (local_row, out_row) in band.chunks_mut(cw * 3).enumerate() {
                let y = y_start + start_row + local_row;
                if self.chroma_format != 0 {
                    self.fill_chroma_row(
                        y,
                        x_start,
                        cw,
                        shift as u32,
                        255,
                        128,
                        &mut vtmp_cb,
                        &mut vtmp_cr,
                        &mut cb_row,
                        &mut cr_row,
                    );
                }
                let y_slice = &self.y_plane[y * w + x_start..y * w + x_start + cw];
                let mut off = 0usize;
                for col in 0..cw {
                    let y8 = (y_slice[col] >> shift).min(255) as i32;
                    let (yy, cb, cr) = color_convert::transcode_to_jfif_ycbcr(
                        y8,
                        cb_row[col],
                        cr_row[col],
                        fr,
                        mc,
                    );
                    out_row[off] = yy;
                    out_row[off + 1] = cb;
                    out_row[off + 2] = cr;
                    off += 3;
                }
            }
        });
        out
    }

    /// Resolve a slice of `alpha_plane` corresponding to cropped row `row`
    /// (frame row `y`), handling both cropped-size (`cw * ch`) and full-size
    /// (`width * height`) alpha planes safely.
    #[inline]
    fn alpha_row_slice(&self, row: usize, y: usize, x_start: usize, cw: usize) -> Option<&[u16]> {
        let a = self.alpha_plane.as_deref()?;
        let ch = self.cropped_height() as usize;
        let w = self.width as usize;
        let h = self.height as usize;
        if a.len() == cw * ch {
            let start = row * cw;
            a.get(start..start + cw)
        } else if a.len() == w * h {
            let start = y * w + x_start;
            a.get(start..start + cw)
        } else {
            let start = row * cw;
            a.get(start..(start + cw).min(a.len()))
        }
    }

    /// Render the cropped picture into `out` as interleaved 8-bit pixels of
    /// `stride` bytes each; `r_pos`/`g_pos`/`b_pos` (and optional `a_pos`) give the
    /// byte offset of each channel within a pixel. For subsampled 4:2:0/4:2:2
    /// formats, chroma is Lanczos-upsampled to luma resolution on the fly in
    /// streaming per-band row scratch buffers (zero full-frame chroma clone,
    /// bit-exact with `bpgdec`).
    fn write_pixels(
        &self,
        out: &mut [u8],
        stride: usize,
        r_pos: usize,
        g_pos: usize,
        b_pos: usize,
        a_pos: Option<usize>,
    ) {
        let shift = self.bit_depth - 8;
        let y_start = self.crop_top as usize;
        let x_start = self.crop_left as usize;
        let cw = self.cropped_width() as usize;
        let ch = self.cropped_height() as usize;
        let w = self.width as usize;
        if cw == 0 || ch == 0 {
            return;
        }
        let w2 = if matches!(self.chroma_format, 1 | 2) {
            w.div_ceil(2)
        } else {
            0
        };

        // RGB (matrix_coeffs == 0) and YCgCo (matrix_coeffs == 8) operate on
        // native `bit_depth` samples (avoiding double-shifting 10/12-bit input).
        // YCbCr matrices downshift to 8-bit to stay bit-exact with `bpgdec`.
        let native_depth_matrix = matches!(self.matrix_coeffs, 0 | 8);
        let sample_shift: u32 = if native_depth_matrix { 0 } else { shift as u32 };
        let max_sample: i32 = if native_depth_matrix {
            (1i32 << self.bit_depth) - 1
        } else {
            255
        };
        let neutral: i32 = if native_depth_matrix {
            1i32 << (self.bit_depth - 1)
        } else {
            128
        };

        let ycbcr_coeffs = color_convert::YcbcrCoeffs::new(self.full_range, self.matrix_coeffs);
        let comp_scale = color_convert::ComponentScale::new(self.bit_depth, self.full_range);
        let row_bytes = cw * stride;

        color_convert::for_each_row_band(
            &mut out[..ch * row_bytes],
            row_bytes,
            |start_row, band| {
                let mut vtmp_cb = vec![0i32; w2];
                let mut vtmp_cr = vec![0i32; w2];
                let mut cb_row = vec![neutral; cw];
                let mut cr_row = vec![neutral; cw];

                for (local_row, out_row) in band.chunks_mut(row_bytes).enumerate() {
                    let row = start_row + local_row;
                    let y = y_start + row;
                    if self.chroma_format != 0 {
                        self.fill_chroma_row(
                            y,
                            x_start,
                            cw,
                            sample_shift,
                            max_sample,
                            neutral,
                            &mut vtmp_cb,
                            &mut vtmp_cr,
                            &mut cb_row,
                            &mut cr_row,
                        );
                    }

                    let y_slice = &self.y_plane[y * w + x_start..y * w + x_start + cw];
                    let alpha_row = if a_pos.is_some() {
                        self.alpha_row_slice(row, y, x_start, cw)
                    } else {
                        None
                    };

                    match self.matrix_coeffs {
                        0 => {
                            // RGB stored in G/B/R planes at native bit_depth.
                            let mut off = 0usize;
                            for col in 0..cw {
                                out_row[off + r_pos] = comp_scale.scale(cr_row[col]);
                                out_row[off + g_pos] = comp_scale.scale(y_slice[col] as i32);
                                out_row[off + b_pos] = comp_scale.scale(cb_row[col]);
                                if let Some(ap) = a_pos {
                                    out_row[off + ap] = alpha_row
                                        .and_then(|arow| arow.get(col))
                                        .map(|&a| (a >> shift).min(255) as u8)
                                        .unwrap_or(255);
                                }
                                off += stride;
                            }
                        }
                        8 => {
                            // YCgCo at native bit_depth.
                            let center = 1i32 << (self.bit_depth - 1);
                            let mut off = 0usize;
                            for col in 0..cw {
                                let y_val = y_slice[col] as i32;
                                let cg = cb_row[col] - center;
                                let co = cr_row[col] - center;
                                out_row[off + r_pos] = comp_scale.scale(y_val - cg + co);
                                out_row[off + g_pos] = comp_scale.scale(y_val + cg);
                                out_row[off + b_pos] = comp_scale.scale(y_val - cg - co);
                                if let Some(ap) = a_pos {
                                    out_row[off + ap] = alpha_row
                                        .and_then(|arow| arow.get(col))
                                        .map(|&a| (a >> shift).min(255) as u8)
                                        .unwrap_or(255);
                                }
                                off += stride;
                            }
                        }
                        _ => {
                            color_convert::ycbcr_row_to_pixels(
                                &ycbcr_coeffs,
                                y_slice,
                                shift,
                                &cb_row,
                                &cr_row,
                                out_row,
                                stride,
                                r_pos,
                                g_pos,
                                b_pos,
                                a_pos,
                                alpha_row,
                            );
                        }
                    }
                }
            },
        );
    }

    /// Convert YCbCr to RGB with conformance window cropping.
    pub fn to_rgb(&self) -> Vec<u8> {
        let total = (self.cropped_width() * self.cropped_height()) as usize;
        let mut rgb = vec![0u8; total * 3];
        self.write_pixels(&mut rgb, 3, 0, 1, 2, None);
        rgb
    }

    /// Convert YCbCr to BGRA with conformance window cropping (blue, green, red,
    /// alpha). Uses real alpha from `alpha_plane` if present, otherwise 255.
    pub fn to_bgra(&self) -> Vec<u8> {
        let total = (self.cropped_width() * self.cropped_height()) as usize;
        let mut bgra = vec![0u8; total * 4];
        self.write_pixels(&mut bgra, 4, 2, 1, 0, Some(3));
        bgra
    }

    /// Convert YCbCr to BGR with conformance window cropping.
    pub fn to_bgr(&self) -> Vec<u8> {
        let total = (self.cropped_width() * self.cropped_height()) as usize;
        let mut bgr = vec![0u8; total * 3];
        self.write_pixels(&mut bgr, 3, 2, 1, 0, None);
        bgr
    }

    /// Write pixels into a pre-allocated RGB buffer. Returns the number of bytes
    /// needed; only writes when `output` is large enough.
    pub fn write_rgb_into(&self, output: &mut [u8]) -> usize {
        let needed = (self.cropped_width() * self.cropped_height()) as usize * 3;
        if output.len() >= needed {
            self.write_pixels(output, 3, 0, 1, 2, None);
        }
        needed
    }

    /// Write pixels into a pre-allocated RGBA buffer. Returns the number of bytes
    /// needed; only writes when `output` is large enough.
    pub fn write_rgba_into(&self, output: &mut [u8]) -> usize {
        let needed = (self.cropped_width() * self.cropped_height()) as usize * 4;
        if output.len() >= needed {
            self.write_pixels(output, 4, 0, 1, 2, Some(3));
        }
        needed
    }

    /// Write pixels into a pre-allocated BGRA buffer. Returns the number of bytes
    /// needed; only writes when `output` is large enough.
    pub fn write_bgra_into(&self, output: &mut [u8]) -> usize {
        let needed = (self.cropped_width() * self.cropped_height()) as usize * 4;
        if output.len() >= needed {
            self.write_pixels(output, 4, 2, 1, 0, Some(3));
        }
        needed
    }

    /// Write pixels into a pre-allocated BGR buffer. Returns the number of bytes
    /// needed; only writes when `output` is large enough.
    pub fn write_bgr_into(&self, output: &mut [u8]) -> usize {
        let needed = (self.cropped_width() * self.cropped_height()) as usize * 3;
        if output.len() >= needed {
            self.write_pixels(output, 3, 2, 1, 0, None);
        }
        needed
    }

    /// Convert YCbCr to RGBA with conformance window cropping.
    /// Uses real alpha values from `alpha_plane` if present, otherwise alpha=255.
    pub fn to_rgba(&self) -> Vec<u8> {
        let total = (self.cropped_width() * self.cropped_height()) as usize;
        let mut rgba = vec![0u8; total * 4];
        self.write_pixels(&mut rgba, 4, 0, 1, 2, Some(3));
        rgba
    }

    /// Set a luma sample
    #[inline]
    pub fn set_y(&mut self, x: u32, y: u32, value: u16) {
        let idx = (y * self.width + x) as usize;
        if idx < self.y_plane.len() {
            self.y_plane[idx] = value;
        }
    }

    /// Set a Cb chroma sample
    #[inline]
    pub fn set_cb(&mut self, x: u32, y: u32, value: u16) {
        let stride = self.c_stride();
        let idx = (y as usize) * stride + (x as usize);
        if idx < self.cb_plane.len() {
            self.cb_plane[idx] = value;
        }
    }

    /// Set a Cr chroma sample
    #[inline]
    pub fn set_cr(&mut self, x: u32, y: u32, value: u16) {
        let stride = self.c_stride();
        let idx = (y as usize) * stride + (x as usize);
        if idx < self.cr_plane.len() {
            self.cr_plane[idx] = value;
        }
    }

    /// Get a luma sample
    #[inline]
    pub fn get_y(&self, x: u32, y: u32) -> u16 {
        let idx = (y * self.width + x) as usize;
        if idx < self.y_plane.len() {
            self.y_plane[idx]
        } else {
            0
        }
    }

    /// Get a Cb chroma sample
    #[inline]
    pub fn get_cb(&self, x: u32, y: u32) -> u16 {
        let stride = self.c_stride();
        let idx = (y as usize) * stride + (x as usize);
        if idx < self.cb_plane.len() {
            self.cb_plane[idx]
        } else {
            128 << (self.bit_depth - 8)
        }
    }

    /// Get a Cr chroma sample
    #[inline]
    pub fn get_cr(&self, x: u32, y: u32) -> u16 {
        let stride = self.c_stride();
        let idx = (y as usize) * stride + (x as usize);
        if idx < self.cr_plane.len() {
            self.cr_plane[idx]
        } else {
            128 << (self.bit_depth - 8)
        }
    }

    /// Get a mutable plane slice and stride for a given component.
    ///
    /// Returns `(plane, stride)` where `plane` is the raw pixel data
    /// and `stride` is the number of pixels per row.
    #[inline]
    pub fn plane_mut(&mut self, c_idx: u8) -> (&mut [u16], usize) {
        match c_idx {
            0 => (&mut self.y_plane, self.width as usize),
            1 => {
                let stride = self.c_stride();
                (&mut self.cb_plane, stride)
            }
            2 => {
                let stride = self.c_stride();
                (&mut self.cr_plane, stride)
            }
            _ => (&mut self.y_plane, self.width as usize),
        }
    }

    /// Get an immutable plane slice and stride for a given component.
    #[inline]
    pub fn plane(&self, c_idx: u8) -> (&[u16], usize) {
        match c_idx {
            0 => (&self.y_plane, self.width as usize),
            1 => {
                let stride = self.c_stride();
                (&self.cb_plane, stride)
            }
            2 => {
                let stride = self.c_stride();
                (&self.cr_plane, stride)
            }
            _ => (&self.y_plane, self.width as usize),
        }
    }

    /// Get chroma plane dimensions (width, height)
    fn chroma_dims(&self) -> (u32, u32) {
        match self.chroma_format {
            0 => (0, 0),
            1 => (self.width.div_ceil(2), self.height.div_ceil(2)),
            2 => (self.width.div_ceil(2), self.height),
            3 => (self.width, self.height),
            _ => (self.width.div_ceil(2), self.height.div_ceil(2)),
        }
    }

    /// Determine the `(width, height)` of `alpha_plane` safely: HEIC auxiliary
    /// alpha is stored at cropped dimensions (`cw * ch`), while synthetic or
    /// uncropped callers may store full-frame dimensions (`width * height`).
    fn alpha_dims(&self, alpha: &[u16]) -> Option<(u32, u32)> {
        let cw = self.cropped_width();
        let ch = self.cropped_height();
        let cropped = (cw as usize).saturating_mul(ch as usize);
        let full = (self.width as usize).saturating_mul(self.height as usize);
        if alpha.len() == cropped && cropped > 0 {
            Some((cw, ch))
        } else if alpha.len() == full && full > 0 {
            Some((self.width, self.height))
        } else {
            None
        }
    }

    /// Rotate a plane 90° clockwise: `dst(dx, dy) = src(dy, oh - 1 - dx)`.
    fn rotate_plane_90_cw(src: &[u16], ow: u32, oh: u32) -> Vec<u16> {
        let nw = oh as usize;
        let nh = ow as usize;
        let ow_u = ow as usize;
        let oh_u = oh as usize;
        let mut dst = vec![0u16; nw * nh];
        for dy in 0..nh {
            let drow = dy * nw;
            for dx in 0..nw {
                dst[drow + dx] = src[(oh_u - 1 - dx) * ow_u + dy];
            }
        }
        dst
    }

    /// Rotate a plane 270° clockwise: `dst(dx, dy) = src(ow - 1 - dy, dx)`.
    fn rotate_plane_270_cw(src: &[u16], ow: u32, oh: u32) -> Vec<u16> {
        let nw = oh as usize;
        let nh = ow as usize;
        let ow_u = ow as usize;
        let mut dst = vec![0u16; nw * nh];
        for dy in 0..nh {
            let drow = dy * nw;
            let sx = ow_u - 1 - dy;
            for dx in 0..nw {
                dst[drow + dx] = src[dx * ow_u + sx];
            }
        }
        dst
    }

    /// Rotate the frame 90° clockwise, returning a new frame.
    ///
    /// For 4:2:2 frames, chroma is upsampled to 4:4:4 at native bit depth before
    /// transposing (returning `chroma_format = 3`) so the rotated chroma is not
    /// mislabeled as 4:2:2 when its subsampling axis flips to vertical (4:4:0).
    pub fn rotate_90_cw(&self) -> Self {
        let ow = self.width;
        let oh = self.height;
        let nw = oh;
        let nh = ow;

        let y_plane = Self::rotate_plane_90_cw(&self.y_plane, ow, oh);

        let alpha_plane = self.alpha_plane.as_ref().and_then(|alpha| {
            let (aw, ah) = self.alpha_dims(alpha)?;
            Some(Self::rotate_plane_90_cw(alpha, aw, ah))
        });

        let (cb_plane, cr_plane, out_chroma_format) = if self.chroma_format == 2 {
            // 4:2:2 -> upsample horizontally to 4:4:4 at native bit depth, then transpose.
            let c_stride = self.c_stride();
            let w2 = (ow as usize).div_ceil(2);
            let max_val = (1i32 << self.bit_depth) - 1;
            let cb_full = color_convert::upsample_chroma_422_native(
                &self.cb_plane,
                w2,
                oh as usize,
                c_stride,
                ow as usize,
                oh as usize,
                max_val,
            );
            let cr_full = color_convert::upsample_chroma_422_native(
                &self.cr_plane,
                w2,
                oh as usize,
                c_stride,
                ow as usize,
                oh as usize,
                max_val,
            );
            (
                Self::rotate_plane_90_cw(&cb_full, ow, oh),
                Self::rotate_plane_90_cw(&cr_full, ow, oh),
                3u8,
            )
        } else {
            let (ocw, och) = self.chroma_dims();
            if ocw > 0
                && och > 0
                && (ocw as usize * och as usize) <= self.cb_plane.len()
                && (ocw as usize * och as usize) <= self.cr_plane.len()
            {
                (
                    Self::rotate_plane_90_cw(&self.cb_plane, ocw, och),
                    Self::rotate_plane_90_cw(&self.cr_plane, ocw, och),
                    self.chroma_format,
                )
            } else {
                (Vec::new(), Vec::new(), self.chroma_format)
            }
        };

        Self {
            width: nw,
            height: nh,
            y_plane,
            cb_plane,
            cr_plane,
            bit_depth: self.bit_depth,
            chroma_format: out_chroma_format,
            crop_left: self.crop_bottom,
            crop_right: self.crop_top,
            crop_top: self.crop_left,
            crop_bottom: self.crop_right,
            deblock_flags: Vec::new(),
            deblock_stride: 0,
            qp_map: Vec::new(),
            alpha_plane,
            full_range: self.full_range,
            matrix_coeffs: self.matrix_coeffs,
        }
    }

    /// Rotate the frame 180° in place without allocating a second frame.
    pub fn rotate_180_in_place(&mut self) {
        let luma_len = (self.width as usize).saturating_mul(self.height as usize);
        if self.y_plane.len() >= luma_len {
            self.y_plane[..luma_len].reverse();
        }
        let (cw, ch) = self.chroma_dims();
        let csz = (cw as usize).saturating_mul(ch as usize);
        if csz > 0 {
            if self.cb_plane.len() >= csz {
                self.cb_plane[..csz].reverse();
            }
            if self.cr_plane.len() >= csz {
                self.cr_plane[..csz].reverse();
            }
        }
        let c_w = self.cropped_width() as usize;
        let c_h = self.cropped_height() as usize;
        if let Some(ref mut alpha) = self.alpha_plane
            && (alpha.len() == c_w * c_h || alpha.len() == luma_len)
        {
            alpha.reverse();
        }
        core::mem::swap(&mut self.crop_left, &mut self.crop_right);
        core::mem::swap(&mut self.crop_top, &mut self.crop_bottom);
        self.deblock_flags.clear();
        self.deblock_stride = 0;
        self.qp_map.clear();
    }

    /// Rotate the frame 180°, returning a new frame
    pub fn rotate_180(&self) -> Self {
        let w = self.width;
        let h = self.height;
        let luma_len = (w as usize) * (h as usize);
        let y_plane: Vec<u16> = self.y_plane[..luma_len].iter().rev().copied().collect();

        let alpha_plane = self.alpha_plane.as_ref().and_then(|alpha| {
            let (aw, ah) = self.alpha_dims(alpha)?;
            let alen = (aw as usize) * (ah as usize);
            Some(alpha[..alen].iter().rev().copied().collect())
        });

        let (cw, ch) = self.chroma_dims();
        let csz = (cw as usize) * (ch as usize);
        let (cb_plane, cr_plane) =
            if csz > 0 && csz <= self.cb_plane.len() && csz <= self.cr_plane.len() {
                (
                    self.cb_plane[..csz].iter().rev().copied().collect(),
                    self.cr_plane[..csz].iter().rev().copied().collect(),
                )
            } else {
                (Vec::new(), Vec::new())
            };

        Self {
            width: w,
            height: h,
            y_plane,
            cb_plane,
            cr_plane,
            bit_depth: self.bit_depth,
            chroma_format: self.chroma_format,
            crop_left: self.crop_right,
            crop_right: self.crop_left,
            crop_top: self.crop_bottom,
            crop_bottom: self.crop_top,
            deblock_flags: Vec::new(),
            deblock_stride: 0,
            qp_map: Vec::new(),
            alpha_plane,
            full_range: self.full_range,
            matrix_coeffs: self.matrix_coeffs,
        }
    }

    /// Rotate the frame 270° clockwise (= 90° counter-clockwise), returning a new frame.
    ///
    /// For 4:2:2 frames, chroma is upsampled to 4:4:4 at native bit depth before
    /// transposing (returning `chroma_format = 3`) so the rotated chroma is not
    /// mislabeled as 4:2:2 when its subsampling axis flips to vertical (4:4:0).
    pub fn rotate_270_cw(&self) -> Self {
        let ow = self.width;
        let oh = self.height;
        let nw = oh;
        let nh = ow;

        let y_plane = Self::rotate_plane_270_cw(&self.y_plane, ow, oh);

        let alpha_plane = self.alpha_plane.as_ref().and_then(|alpha| {
            let (aw, ah) = self.alpha_dims(alpha)?;
            Some(Self::rotate_plane_270_cw(alpha, aw, ah))
        });

        let (cb_plane, cr_plane, out_chroma_format) = if self.chroma_format == 2 {
            // 4:2:2 -> upsample horizontally to 4:4:4 at native bit depth, then transpose.
            let c_stride = self.c_stride();
            let w2 = (ow as usize).div_ceil(2);
            let max_val = (1i32 << self.bit_depth) - 1;
            let cb_full = color_convert::upsample_chroma_422_native(
                &self.cb_plane,
                w2,
                oh as usize,
                c_stride,
                ow as usize,
                oh as usize,
                max_val,
            );
            let cr_full = color_convert::upsample_chroma_422_native(
                &self.cr_plane,
                w2,
                oh as usize,
                c_stride,
                ow as usize,
                oh as usize,
                max_val,
            );
            (
                Self::rotate_plane_270_cw(&cb_full, ow, oh),
                Self::rotate_plane_270_cw(&cr_full, ow, oh),
                3u8,
            )
        } else {
            let (ocw, och) = self.chroma_dims();
            if ocw > 0
                && och > 0
                && (ocw as usize * och as usize) <= self.cb_plane.len()
                && (ocw as usize * och as usize) <= self.cr_plane.len()
            {
                (
                    Self::rotate_plane_270_cw(&self.cb_plane, ocw, och),
                    Self::rotate_plane_270_cw(&self.cr_plane, ocw, och),
                    self.chroma_format,
                )
            } else {
                (Vec::new(), Vec::new(), self.chroma_format)
            }
        };

        Self {
            width: nw,
            height: nh,
            y_plane,
            cb_plane,
            cr_plane,
            bit_depth: self.bit_depth,
            chroma_format: out_chroma_format,
            crop_left: self.crop_top,
            crop_right: self.crop_bottom,
            crop_top: self.crop_right,
            crop_bottom: self.crop_left,
            deblock_flags: Vec::new(),
            deblock_stride: 0,
            qp_map: Vec::new(),
            alpha_plane,
            full_range: self.full_range,
            matrix_coeffs: self.matrix_coeffs,
        }
    }

    fn mirror_plane_horizontal(src: &[u16], w: u32, h: u32) -> Vec<u16> {
        let wu = w as usize;
        let hu = h as usize;
        let mut dst = vec![0u16; wu * hu];
        for (drow, srow) in dst.chunks_exact_mut(wu).zip(src.chunks_exact(wu)) {
            for (d, &s) in drow.iter_mut().zip(srow.iter().rev()) {
                *d = s;
            }
        }
        dst
    }

    fn mirror_plane_vertical(src: &[u16], w: u32, h: u32) -> Vec<u16> {
        let wu = w as usize;
        let hu = h as usize;
        let mut dst = vec![0u16; wu * hu];
        for (drow, srow) in dst
            .chunks_exact_mut(wu)
            .zip(src[..wu * hu].chunks_exact(wu).rev())
        {
            drow.copy_from_slice(srow);
        }
        dst
    }

    /// Mirror the frame horizontally (left-right flip) in place without extra allocations.
    pub fn mirror_horizontal_in_place(&mut self) {
        let w = self.width as usize;
        let h = self.height as usize;
        if w > 0 && self.y_plane.len() >= w * h {
            for row in self.y_plane[..w * h].chunks_exact_mut(w) {
                row.reverse();
            }
        }
        let (cw, ch) = self.chroma_dims();
        let cwu = cw as usize;
        let chu = ch as usize;
        if cwu > 0 && chu > 0 {
            if self.cb_plane.len() >= cwu * chu {
                for row in self.cb_plane[..cwu * chu].chunks_exact_mut(cwu) {
                    row.reverse();
                }
            }
            if self.cr_plane.len() >= cwu * chu {
                for row in self.cr_plane[..cwu * chu].chunks_exact_mut(cwu) {
                    row.reverse();
                }
            }
        }
        let crop_w = self.cropped_width() as usize;
        let crop_h = self.cropped_height() as usize;
        if let Some(ref mut alpha) = self.alpha_plane {
            let aw = if alpha.len() == crop_w * crop_h && crop_w > 0 {
                Some(crop_w)
            } else if alpha.len() == w * h && w > 0 {
                Some(w)
            } else {
                None
            };
            if let Some(aw) = aw {
                for row in alpha.chunks_exact_mut(aw) {
                    row.reverse();
                }
            }
        }
        core::mem::swap(&mut self.crop_left, &mut self.crop_right);
        self.deblock_flags.clear();
        self.deblock_stride = 0;
        self.qp_map.clear();
    }

    /// Mirror the frame vertically (top-bottom flip) in place without extra allocations.
    pub fn mirror_vertical_in_place(&mut self) {
        fn flip_rows(plane: &mut [u16], w: usize, h: usize) {
            if w == 0 || h < 2 || plane.len() < w * h {
                return;
            }
            let slice = &mut plane[..w * h];
            for y in 0..h / 2 {
                let top_start = y * w;
                let bot_start = (h - 1 - y) * w;
                let (head, tail) = slice.split_at_mut(bot_start);
                head[top_start..top_start + w].swap_with_slice(&mut tail[..w]);
            }
        }
        let w = self.width as usize;
        let h = self.height as usize;
        flip_rows(&mut self.y_plane, w, h);
        let (cw, ch) = self.chroma_dims();
        flip_rows(&mut self.cb_plane, cw as usize, ch as usize);
        flip_rows(&mut self.cr_plane, cw as usize, ch as usize);
        let crop_w = self.cropped_width() as usize;
        let crop_h = self.cropped_height() as usize;
        if let Some(ref mut alpha) = self.alpha_plane {
            if alpha.len() == crop_w * crop_h && crop_w > 0 {
                flip_rows(alpha, crop_w, crop_h);
            } else if alpha.len() == w * h && w > 0 {
                flip_rows(alpha, w, h);
            }
        }
        core::mem::swap(&mut self.crop_top, &mut self.crop_bottom);
        self.deblock_flags.clear();
        self.deblock_stride = 0;
        self.qp_map.clear();
    }

    /// Mirror the frame about the vertical axis (left-right flip)
    pub fn mirror_horizontal(&self) -> Self {
        let w = self.width;
        let h = self.height;

        let y_plane = Self::mirror_plane_horizontal(&self.y_plane, w, h);

        let alpha_plane = self.alpha_plane.as_ref().and_then(|alpha| {
            let (aw, ah) = self.alpha_dims(alpha)?;
            Some(Self::mirror_plane_horizontal(alpha, aw, ah))
        });

        let (cw, ch) = self.chroma_dims();
        let (cb_plane, cr_plane) = if cw > 0
            && ch > 0
            && (cw as usize * ch as usize) <= self.cb_plane.len()
            && (cw as usize * ch as usize) <= self.cr_plane.len()
        {
            (
                Self::mirror_plane_horizontal(&self.cb_plane, cw, ch),
                Self::mirror_plane_horizontal(&self.cr_plane, cw, ch),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        Self {
            width: w,
            height: h,
            y_plane,
            cb_plane,
            cr_plane,
            bit_depth: self.bit_depth,
            chroma_format: self.chroma_format,
            crop_left: self.crop_right,
            crop_right: self.crop_left,
            crop_top: self.crop_top,
            crop_bottom: self.crop_bottom,
            deblock_flags: Vec::new(),
            deblock_stride: 0,
            qp_map: Vec::new(),
            alpha_plane,
            full_range: self.full_range,
            matrix_coeffs: self.matrix_coeffs,
        }
    }

    /// Mirror the frame about the horizontal axis (top-bottom flip)
    pub fn mirror_vertical(&self) -> Self {
        let w = self.width;
        let h = self.height;

        let y_plane = Self::mirror_plane_vertical(&self.y_plane, w, h);

        let alpha_plane = self.alpha_plane.as_ref().and_then(|alpha| {
            let (aw, ah) = self.alpha_dims(alpha)?;
            Some(Self::mirror_plane_vertical(alpha, aw, ah))
        });

        let (cw, ch) = self.chroma_dims();
        let (cb_plane, cr_plane) = if cw > 0
            && ch > 0
            && (cw as usize * ch as usize) <= self.cb_plane.len()
            && (cw as usize * ch as usize) <= self.cr_plane.len()
        {
            (
                Self::mirror_plane_vertical(&self.cb_plane, cw, ch),
                Self::mirror_plane_vertical(&self.cr_plane, cw, ch),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        Self {
            width: w,
            height: h,
            y_plane,
            cb_plane,
            cr_plane,
            bit_depth: self.bit_depth,
            chroma_format: self.chroma_format,
            crop_left: self.crop_left,
            crop_right: self.crop_right,
            crop_top: self.crop_bottom,
            crop_bottom: self.crop_top,
            deblock_flags: Vec::new(),
            deblock_stride: 0,
            qp_map: Vec::new(),
            alpha_plane,
            full_range: self.full_range,
            matrix_coeffs: self.matrix_coeffs,
        }
    }
}
