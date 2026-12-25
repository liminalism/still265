//! Sample Adaptive Offset filter (H.265 Section 8.7.3)
//!
//! Applied after deblocking to reduce banding and ringing artifacts.
//! Two modes per CTB: Band Offset (BO) and Edge Offset (EO).

use alloc::vec;
use alloc::vec::Vec;

use super::picture::DecodedFrame;
use super::tile::TileGrid;

/// SAO parameters for one CTB
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaoInfo {
    /// SAO type per component: 0=off, 1=band offset, 2=edge offset
    /// [0]=Y, [1]=Cb, [2]=Cr
    pub sao_type_idx: [u8; 3],
    /// Edge offset class per component (0-3, only used when type==2)
    /// 0=horizontal, 1=vertical, 2=diagonal 135°, 3=diagonal 45°
    pub sao_eo_class: [u8; 3],
    /// Band position per component (0-31, only used when type==1)
    pub sao_band_position: [u8; 3],
    /// Signed offset values per component, 4 values each
    /// For band offset: offsets for 4 consecutive bands starting at band_position
    /// For edge offset: offsets[0]=cat1(+), [1]=cat2(+), [2]=cat3(-), [3]=cat4(-)
    pub sao_offset_val: [[i8; 4]; 3],
}

/// SAO map for the entire frame, stored at CTB granularity
pub struct SaoMap {
    pub data: Vec<SaoInfo>,
    pub width_ctbs: u32,
    pub height_ctbs: u32,
}

impl SaoMap {
    pub fn new(width_ctbs: u32, height_ctbs: u32) -> Self {
        Self {
            data: vec![SaoInfo::default(); (width_ctbs * height_ctbs) as usize],
            width_ctbs,
            height_ctbs,
        }
    }

    #[inline]
    pub fn get(&self, ctb_x: u32, ctb_y: u32) -> &SaoInfo {
        &self.data[(ctb_y * self.width_ctbs + ctb_x) as usize]
    }

    #[inline]
    pub fn get_mut(&mut self, ctb_x: u32, ctb_y: u32) -> &mut SaoInfo {
        &mut self.data[(ctb_y * self.width_ctbs + ctb_x) as usize]
    }
}

/// Apply SAO filter to the entire frame
pub fn apply_sao(frame: &mut DecodedFrame, sao_map: &SaoMap, ctb_size: u32) {
    apply_sao_threads(frame, sao_map, ctb_size, 1);
}

/// [`apply_sao`] with CTB strips distributed over up to `threads` scoped
/// threads. Byte-identical to the serial pass: uses a 3-row rolling buffer
/// per worker (plus at most 1 top/bottom pre-SAO halo row per strip boundary)
/// instead of cloning full planes.
pub fn apply_sao_threads(
    frame: &mut DecodedFrame,
    sao_map: &SaoMap,
    ctb_size: u32,
    threads: usize,
) {
    apply_sao_with_tiles(frame, sao_map, ctb_size, threads, None);
}

/// Like [`apply_sao_threads`], but when `tile_grid` is `Some(grid)` (i.e.
/// `loop_filter_across_tiles_enabled_flag == false` with multiple tiles),
/// skips EO modification for samples whose neighbors lie in another tile
/// per H.265 8.7.3.2.
pub fn apply_sao_with_tiles(
    frame: &mut DecodedFrame,
    sao_map: &SaoMap,
    ctb_size: u32,
    threads: usize,
    tile_grid: Option<&TileGrid>,
) {
    if sao_map.width_ctbs == 0 || sao_map.height_ctbs == 0 || ctb_size == 0 {
        return;
    }

    let tile_grid = tile_grid.filter(|tg| !tg.is_single());

    let mut active = [false; 3];
    let mut has_eo = [false; 3];
    for sao in &sao_map.data {
        for c in 0..3 {
            let t = sao.sao_type_idx[c];
            if t != 0 {
                active[c] = true;
                if t == 2 {
                    has_eo[c] = true;
                }
            }
        }
        if has_eo[0] && has_eo[1] && has_eo[2] {
            break;
        }
    }

    if !active[0] && !active[1] && !active[2] {
        return;
    }

    let width = frame.width;
    let height = frame.height;
    let bit_depth = frame.bit_depth;
    let y_stride = frame.y_stride();
    let c_stride = frame.c_stride();
    let (sub_x, sub_y) = match frame.chroma_format {
        1 => (2u32, 2u32),
        2 => (2, 1),
        3 => (1, 1),
        _ => (1, 1),
    };
    let has_chroma = frame.chroma_format > 0 && c_stride > 0;

    let mut jobs: Vec<PlaneStripJob<'_>> = Vec::new();
    let workers = threads.clamp(1, sao_map.height_ctbs as usize);

    if active[0] && y_stride > 0 && !frame.y_plane.is_empty() {
        let plane_h = height.min((frame.y_plane.len() / y_stride) as u32);
        push_plane_strip_jobs(
            &mut jobs,
            &mut frame.y_plane,
            y_stride,
            width,
            plane_h,
            ctb_size,
            ctb_size,
            0,
            has_eo[0],
            sao_map.height_ctbs,
            workers,
        );
    }

    if has_chroma {
        let c_w = width / sub_x;
        let c_h_nominal = height / sub_y;
        let c_ctb_w = ctb_size / sub_x;
        let c_ctb_h = ctb_size / sub_y;
        if active[1] && !frame.cb_plane.is_empty() {
            let plane_h = c_h_nominal.min((frame.cb_plane.len() / c_stride) as u32);
            push_plane_strip_jobs(
                &mut jobs,
                &mut frame.cb_plane,
                c_stride,
                c_w,
                plane_h,
                c_ctb_w,
                c_ctb_h,
                1,
                has_eo[1],
                sao_map.height_ctbs,
                workers,
            );
        }
        if active[2] && !frame.cr_plane.is_empty() {
            let plane_h = c_h_nominal.min((frame.cr_plane.len() / c_stride) as u32);
            push_plane_strip_jobs(
                &mut jobs,
                &mut frame.cr_plane,
                c_stride,
                c_w,
                plane_h,
                c_ctb_w,
                c_ctb_h,
                2,
                has_eo[2],
                sao_map.height_ctbs,
                workers,
            );
        }
    }

    let num_workers = threads.clamp(1, jobs.len().max(1));
    if num_workers <= 1 {
        for job in jobs {
            run_plane_strip_job(job, sao_map, bit_depth, tile_grid);
        }
        return;
    }

    let mut worker_jobs: Vec<Vec<PlaneStripJob<'_>>> =
        (0..num_workers).map(|_| Vec::new()).collect();
    for (i, job) in jobs.into_iter().enumerate() {
        worker_jobs[i % num_workers].push(job);
    }
    std::thread::scope(|scope| {
        for batch in worker_jobs {
            scope.spawn(move || {
                for job in batch {
                    run_plane_strip_job(job, sao_map, bit_depth, tile_grid);
                }
            });
        }
    });
}

struct PlaneStripJob<'a> {
    strip: &'a mut [u16],
    stride: usize,
    plane_w: u32,
    plane_h: u32,
    ctb_w: u32,
    ctb_h: u32,
    c_idx: usize,
    has_eo: bool,
    ctb_y0: u32,
    ctb_y1: u32,
    y0: u32,
    y1: u32,
    /// Pre-SAO row `y0 - 1` (present only when `has_eo && y0 > 0`).
    top_halo: Vec<u16>,
    /// Pre-SAO row `y1` (present only when `has_eo && y1 < plane_h`).
    bot_halo: Vec<u16>,
}

/// Partition one plane into up to `workers` disjoint CTB-row strips and copy
/// only the 1-row pre-SAO halos needed across strip boundaries (when `has_eo`).
#[allow(clippy::too_many_arguments)]
fn push_plane_strip_jobs<'a>(
    jobs: &mut Vec<PlaneStripJob<'a>>,
    plane: &'a mut [u16],
    stride: usize,
    plane_w: u32,
    plane_h: u32,
    ctb_w: u32,
    ctb_h: u32,
    c_idx: usize,
    has_eo: bool,
    height_ctbs: u32,
    workers: usize,
) {
    if plane_w == 0 || plane_h == 0 || ctb_w == 0 || ctb_h == 0 {
        return;
    }
    let num_strips = workers.clamp(1, height_ctbs as usize);
    let ctb_rows_per_strip = height_ctbs.div_ceil(num_strips as u32);

    // Pre-copy boundary halo rows before splitting mutably.
    let mut strip_ranges = Vec::with_capacity(num_strips);
    let mut halos: Vec<(Vec<u16>, Vec<u16>)> = Vec::with_capacity(num_strips);
    for s in 0..num_strips as u32 {
        let ctb_y0 = s * ctb_rows_per_strip;
        if ctb_y0 >= height_ctbs {
            break;
        }
        let ctb_y1 = (ctb_y0 + ctb_rows_per_strip).min(height_ctbs);
        let y0 = (ctb_y0 * ctb_h).min(plane_h);
        let y1 = (ctb_y1 * ctb_h).min(plane_h);
        if y0 >= y1 {
            break;
        }
        let top_halo = if has_eo && y0 > 0 {
            let off = (y0 - 1) as usize * stride;
            plane[off..off + stride].to_vec()
        } else {
            Vec::new()
        };
        let bot_halo = if has_eo && y1 < plane_h {
            let off = y1 as usize * stride;
            plane[off..off + stride].to_vec()
        } else {
            Vec::new()
        };
        strip_ranges.push((ctb_y0, ctb_y1, y0, y1));
        halos.push((top_halo, bot_halo));
    }

    let mut rest = plane;
    for ((ctb_y0, ctb_y1, y0, y1), (top_halo, bot_halo)) in
        strip_ranges.into_iter().zip(halos.into_iter())
    {
        let strip_len = (y1 - y0) as usize * stride;
        let (strip, tail) = rest.split_at_mut(strip_len);
        rest = tail;
        jobs.push(PlaneStripJob {
            strip,
            stride,
            plane_w,
            plane_h,
            ctb_w,
            ctb_h,
            c_idx,
            has_eo,
            ctb_y0,
            ctb_y1,
            y0,
            y1,
            top_halo,
            bot_halo,
        });
    }
}

fn run_plane_strip_job(
    job: PlaneStripJob<'_>,
    sao_map: &SaoMap,
    bit_depth: u8,
    tile_grid: Option<&TileGrid>,
) {
    let PlaneStripJob {
        strip,
        stride,
        plane_w,
        plane_h,
        ctb_w,
        ctb_h,
        c_idx,
        has_eo,
        ctb_y0,
        ctb_y1,
        y0,
        y1,
        top_halo,
        bot_halo,
    } = job;

    let max_val = (1i32 << bit_depth) - 1;
    let band_shift = bit_depth - 5;

    // Fast path when no CTB on this plane uses EO: pure in-place Band Offset.
    if !has_eo {
        for ctb_y in ctb_y0..ctb_y1 {
            let cy_start = (ctb_y * ctb_h).min(y1);
            let cy_end = ((ctb_y + 1) * ctb_h).min(y1);
            if cy_start >= cy_end {
                continue;
            }
            for ctb_x in 0..sao_map.width_ctbs {
                let sao = sao_map.get(ctb_x, ctb_y);
                if sao.sao_type_idx[c_idx] != 1 {
                    continue;
                }
                let x_start = ctb_x * ctb_w;
                let x_end = (x_start + ctb_w).min(plane_w);
                if x_start >= x_end {
                    continue;
                }
                apply_sao_band_inplace(
                    strip,
                    y0,
                    stride as u32,
                    x_start,
                    cy_start,
                    x_end,
                    cy_end,
                    sao.sao_band_position[c_idx],
                    &sao.sao_offset_val[c_idx],
                    bit_depth,
                );
            }
        }
        return;
    }

    // 3-row rolling buffer path for planes that have Edge Offset (zero full-plane clone).
    let mut prev_row = vec![0u16; stride];
    let mut curr_row = vec![0u16; stride];
    let mut next_row = vec![0u16; stride];

    if y0 > 0 {
        prev_row.copy_from_slice(&top_halo);
    }
    curr_row.copy_from_slice(&strip[0..stride]);
    if y0 + 1 < y1 {
        next_row.copy_from_slice(&strip[stride..2 * stride]);
    } else if y1 < plane_h {
        next_row.copy_from_slice(&bot_halo);
    }

    for ctb_y in ctb_y0..ctb_y1 {
        let (tile_y0, tile_y1) = if let Some(tg) = tile_grid {
            let trow = tg.tile_row_of_ctb(ctb_y) as usize;
            (
                tg.row_bd[trow] * ctb_h,
                (tg.row_bd[trow + 1] * ctb_h).min(plane_h),
            )
        } else {
            (0, plane_h)
        };
        let row_y_start = (ctb_y * ctb_h).min(y1);
        let row_y_end = ((ctb_y + 1) * ctb_h).min(y1);

        for y in row_y_start..row_y_end {
            let dst_off = (y - y0) as usize * stride;
            let dst_row = &mut strip[dst_off..dst_off + stride];

            for ctb_x in 0..sao_map.width_ctbs {
                let sao = sao_map.get(ctb_x, ctb_y);
                let sao_type = sao.sao_type_idx[c_idx];
                if sao_type == 0 {
                    continue;
                }
                let x_start = ctb_x * ctb_w;
                let x_end = (x_start + ctb_w).min(plane_w);
                if x_start >= x_end {
                    continue;
                }

                match sao_type {
                    1 => {
                        let band_position = sao.sao_band_position[c_idx];
                        let offsets = &sao.sao_offset_val[c_idx];
                        let mut band_table = [0i8; 32];
                        for k in 0..4u8 {
                            band_table[((band_position + k) & 31) as usize] = offsets[k as usize];
                        }
                        for x in x_start as usize..x_end as usize {
                            let sample = (curr_row[x] as i32).min(max_val);
                            let offset = band_table[(sample >> band_shift) as usize] as i32;
                            if offset != 0 {
                                dst_row[x] = (sample + offset).clamp(0, max_val) as u16;
                            }
                        }
                    }
                    2 => {
                        let (tile_x0, tile_x1) = if let Some(tg) = tile_grid {
                            let tcol = tg.tile_col_of_ctb(ctb_x) as usize;
                            (
                                tg.col_bd[tcol] * ctb_w,
                                (tg.col_bd[tcol + 1] * ctb_w).min(plane_w),
                            )
                        } else {
                            (0, plane_w)
                        };
                        apply_sao_edge_row(
                            &prev_row,
                            &curr_row,
                            &next_row,
                            dst_row,
                            y,
                            x_start,
                            x_end,
                            tile_x0,
                            tile_x1,
                            tile_y0,
                            tile_y1,
                            sao.sao_eo_class[c_idx],
                            &sao.sao_offset_val[c_idx],
                            max_val,
                        );
                    }
                    _ => {}
                }
            }

            // Advance 3-row rolling window to y + 1.
            core::mem::swap(&mut prev_row, &mut curr_row);
            core::mem::swap(&mut curr_row, &mut next_row);
            if y + 2 < y1 {
                let src_off = (y + 2 - y0) as usize * stride;
                next_row.copy_from_slice(&strip[src_off..src_off + stride]);
            } else if y + 2 == y1 && y1 < plane_h {
                next_row.copy_from_slice(&bot_halo);
            }
        }
    }
}

/// Apply SAO edge offset (type 2) to one CTB span `[x_start, x_end)` of row `y`,
/// reading unmodified pre-SAO neighbors from the 3-row rolling buffer and
/// respecting `[tile_x0, tile_x1) x [tile_y0, tile_y1)` boundary availability.
#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_sao_edge_row(
    prev_row: &[u16],
    curr_row: &[u16],
    next_row: &[u16],
    dst_row: &mut [u16],
    y: u32,
    x_start: u32,
    x_end: u32,
    tile_x0: u32,
    tile_x1: u32,
    tile_y0: u32,
    tile_y1: u32,
    eo_class: u8,
    sao_offsets: &[i8; 4],
    max_val: i32,
) {
    let offset_table: [i32; 5] = [
        sao_offsets[0] as i32,
        sao_offsets[1] as i32,
        0,
        -(sao_offsets[2] as i32),
        -(sao_offsets[3] as i32),
    ];

    match eo_class & 3 {
        0 => {
            // Horizontal: n0 = (x - 1, y), n1 = (x + 1, y)
            let sx0 = x_start.max(tile_x0 + 1) as usize;
            let sx1 = x_end.min(tile_x1.saturating_sub(1)) as usize;
            for x in sx0..sx1 {
                let sample = curr_row[x] as i32;
                let sign0 = (sample - curr_row[x - 1] as i32).signum();
                let sign1 = (sample - curr_row[x + 1] as i32).signum();
                let offset = offset_table[(2 + sign0 + sign1) as usize];
                if offset != 0 {
                    dst_row[x] = (sample + offset).clamp(0, max_val) as u16;
                }
            }
        }
        1 => {
            // Vertical: n0 = (x, y - 1), n1 = (x, y + 1)
            if y <= tile_y0 || y + 1 >= tile_y1 {
                return;
            }
            for x in x_start as usize..x_end as usize {
                let sample = curr_row[x] as i32;
                let sign0 = (sample - prev_row[x] as i32).signum();
                let sign1 = (sample - next_row[x] as i32).signum();
                let offset = offset_table[(2 + sign0 + sign1) as usize];
                if offset != 0 {
                    dst_row[x] = (sample + offset).clamp(0, max_val) as u16;
                }
            }
        }
        2 => {
            // 135° diagonal: n0 = (x - 1, y - 1), n1 = (x + 1, y + 1)
            if y <= tile_y0 || y + 1 >= tile_y1 {
                return;
            }
            let sx0 = x_start.max(tile_x0 + 1) as usize;
            let sx1 = x_end.min(tile_x1.saturating_sub(1)) as usize;
            for x in sx0..sx1 {
                let sample = curr_row[x] as i32;
                let sign0 = (sample - prev_row[x - 1] as i32).signum();
                let sign1 = (sample - next_row[x + 1] as i32).signum();
                let offset = offset_table[(2 + sign0 + sign1) as usize];
                if offset != 0 {
                    dst_row[x] = (sample + offset).clamp(0, max_val) as u16;
                }
            }
        }
        _ => {
            // 45° diagonal: n0 = (x + 1, y - 1), n1 = (x - 1, y + 1)
            if y <= tile_y0 || y + 1 >= tile_y1 {
                return;
            }
            let sx0 = x_start.max(tile_x0 + 1) as usize;
            let sx1 = x_end.min(tile_x1.saturating_sub(1)) as usize;
            for x in sx0..sx1 {
                let sample = curr_row[x] as i32;
                let sign0 = (sample - prev_row[x + 1] as i32).signum();
                let sign1 = (sample - next_row[x - 1] as i32).signum();
                let offset = offset_table[(2 + sign0 + sign1) as usize];
                if offset != 0 {
                    dst_row[x] = (sample + offset).clamp(0, max_val) as u16;
                }
            }
        }
    }
}

/// Apply SAO band offset in-place (type 1). Reads and writes same buffer.
/// `plane` may be a band of the full plane starting at row `band_y0`
/// (`y_start >= band_y0`); coordinates stay plane-global.
#[allow(clippy::too_many_arguments)]
fn apply_sao_band_inplace(
    plane: &mut [u16],
    band_y0: u32,
    stride: u32,
    x_start: u32,
    y_start: u32,
    x_end: u32,
    y_end: u32,
    band_position: u8,
    offsets: &[i8; 4],
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let band_shift = bit_depth - 5;

    // Build lookup table for the 32 bands
    let mut band_table = [0i8; 32];
    for k in 0..4u8 {
        let band_idx = (band_position + k) & 31;
        band_table[band_idx as usize] = offsets[k as usize];
    }

    for y in y_start..y_end {
        let row = ((y - band_y0) * stride) as usize;
        for x in x_start..x_end {
            let idx = row + x as usize;
            let sample = (plane[idx] as i32).min(max_val);
            let band = (sample >> band_shift) as usize;
            let offset = band_table[band] as i32;
            if offset != 0 {
                plane[idx] = (sample + offset).clamp(0, max_val) as u16;
            }
        }
    }
}
