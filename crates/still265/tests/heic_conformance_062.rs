use still265::internal::bpg_decode::heic::{
    decode_heic, decode_heic_to_frame, get_heic_image_info,
};
use still265::internal::bpg_decode::{DecodeError, DecoderConfig, PixelLayout};
use still265::internal::bpg_encode::EncoderTuning;
use still265::internal::bpg_encode::heic::{
    HeicEncodeOptions, ImageOrientation, encode_heic_still_image,
};
use still265::internal::bpg_image::{ChromaFormat, ColorSpace, Image};
use still265::{DeblockMode, Effort, RustStillHevcEncoder, SaoMode, encode_bpg};

// ---------------------------------------------------------------------------
// Helpers for building synthetic HEIF boxes around genuine encoded HEVC items
// ---------------------------------------------------------------------------

fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (payload.len() + 8) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + body.len());
    payload.push(version);
    payload.push(((flags >> 16) & 0xff) as u8);
    payload.push(((flags >> 8) & 0xff) as u8);
    payload.push((flags & 0xff) as u8);
    payload.extend_from_slice(body);
    make_box(fourcc, &payload)
}

fn find_box_payload<'a>(mut data: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    while data.len() >= 8 {
        let size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
        if size < 8 || size > data.len() {
            return None;
        }
        if &data[4..8] == target {
            return Some(&data[8..size]);
        }
        data = &data[size..];
    }
    None
}

/// Extract `(hvcc_payload, item_payload_bytes)` from a single-item HEIC built by `encode_heic`.
fn extract_hvcc_and_mdat(heic: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let meta = find_box_payload(heic, b"meta").expect("meta box");
    let iprp = find_box_payload(&meta[4..], b"iprp").expect("iprp box");
    let ipco = find_box_payload(iprp, b"ipco").expect("ipco box");
    let hvcc = find_box_payload(ipco, b"hvcC").expect("hvcC box").to_vec();
    let mdat = find_box_payload(heic, b"mdat").expect("mdat box").to_vec();
    (hvcc, mdat)
}

/// Collect transformative property boxes `(fourcc, first_payload_byte)` from an encoded HEIC.
fn extract_transform_boxes(heic: &[u8]) -> Vec<([u8; 4], u8)> {
    let meta = find_box_payload(heic, b"meta").expect("meta box");
    let iprp = find_box_payload(&meta[4..], b"iprp").expect("iprp box");
    let mut ipco = find_box_payload(iprp, b"ipco").expect("ipco box");
    let mut out = Vec::new();
    while ipco.len() >= 8 {
        let size = u32::from_be_bytes([ipco[0], ipco[1], ipco[2], ipco[3]]) as usize;
        let fourcc: [u8; 4] = ipco[4..8].try_into().unwrap();
        let body = &ipco[8..size];
        if (&fourcc == b"irot" || &fourcc == b"imir") && !body.is_empty() {
            out.push((fourcc, body[0]));
        }
        ipco = &ipco[size..];
    }
    out
}

struct SyntheticItem {
    id: u16,
    item_type: [u8; 4],
    /// Extents inside `mdat` (each entry is a byte chunk; multiple entries become multi-extent iloc).
    extents: Vec<Vec<u8>>,
}

struct SyntheticRef {
    ref_type: [u8; 4],
    from_id: u16,
    to_ids: Vec<u16>,
}

/// Build a valid HEIF container with caller-controlled `ipco`, `ipma` boxes (one or more),
/// `iref` references, and single- or multi-extent `iloc` entries.
fn build_heif(
    primary_id: u16,
    items: &[SyntheticItem],
    ipco_props: &[Vec<u8>],
    ipma_boxes: &[Vec<(u16, Vec<(u8, bool)>)>],
    refs: &[SyntheticRef],
) -> Vec<u8> {
    let ftyp = make_box(b"ftyp", b"mif1\0\0\0\0mif1heic");

    let mut hdlr_body = Vec::new();
    hdlr_body.extend_from_slice(&0u32.to_be_bytes());
    hdlr_body.extend_from_slice(b"pict");
    hdlr_body.extend_from_slice(&[0u8; 12]);
    hdlr_body.extend_from_slice(b"test\0");
    let hdlr = full_box(b"hdlr", 0, 0, &hdlr_body);

    let pitm = full_box(b"pitm", 0, 0, &primary_id.to_be_bytes());

    let mut iinf_body = Vec::new();
    iinf_body.extend_from_slice(&(items.len() as u16).to_be_bytes());
    for item in items {
        let mut infe_body = Vec::new();
        infe_body.extend_from_slice(&item.id.to_be_bytes());
        infe_body.extend_from_slice(&0u16.to_be_bytes());
        infe_body.extend_from_slice(&item.item_type);
        infe_body.push(0); // empty name
        iinf_body.extend_from_slice(&full_box(b"infe", 2, 0, &infe_body));
    }
    let iinf = full_box(b"iinf", 0, 0, &iinf_body);

    let iref = if refs.is_empty() {
        Vec::new()
    } else {
        let mut body = Vec::new();
        for r in refs {
            let mut entry = Vec::new();
            entry.extend_from_slice(&r.from_id.to_be_bytes());
            entry.extend_from_slice(&(r.to_ids.len() as u16).to_be_bytes());
            for &to in &r.to_ids {
                entry.extend_from_slice(&to.to_be_bytes());
            }
            body.extend_from_slice(&make_box(&r.ref_type, &entry));
        }
        full_box(b"iref", 0, 0, &body)
    };

    let mut ipco_payload = Vec::new();
    for p in ipco_props {
        ipco_payload.extend_from_slice(p);
    }
    let ipco = make_box(b"ipco", &ipco_payload);

    let mut iprp_payload = ipco;
    for ipma_entries in ipma_boxes {
        let mut ipma_body = Vec::new();
        ipma_body.extend_from_slice(&(ipma_entries.len() as u32).to_be_bytes());
        for (item_id, assocs) in ipma_entries {
            ipma_body.extend_from_slice(&item_id.to_be_bytes());
            ipma_body.push(assocs.len() as u8);
            for &(idx, essential) in assocs {
                ipma_body.push(idx | if essential { 0x80 } else { 0 });
            }
        }
        iprp_payload.extend_from_slice(&full_box(b"ipma", 0, 0, &ipma_body));
    }
    let iprp = make_box(b"iprp", &iprp_payload);

    // Lay out mdat with 4-byte separator padding between extents so multi-extent iloc
    // actually tests non-contiguous extents.
    let mut mdat_payload = Vec::new();
    let mut extent_rel_offsets: Vec<Vec<(u32, u32)>> = Vec::with_capacity(items.len());
    for item in items {
        let mut item_exts = Vec::with_capacity(item.extents.len());
        for (ei, ext) in item.extents.iter().enumerate() {
            if ei > 0 {
                mdat_payload.extend_from_slice(b"PAD!");
            }
            let rel = mdat_payload.len() as u32;
            mdat_payload.extend_from_slice(ext);
            item_exts.push((rel, ext.len() as u32));
        }
        extent_rel_offsets.push(item_exts);
    }

    let build_iloc = |base: u32| -> Vec<u8> {
        let mut body = Vec::new();
        body.push(0x44); // 4-byte offset and length
        body.push(0x00); // 0-byte base offset
        body.extend_from_slice(&(items.len() as u16).to_be_bytes());
        for (item, exts) in items.iter().zip(&extent_rel_offsets) {
            body.extend_from_slice(&item.id.to_be_bytes());
            body.extend_from_slice(&0u16.to_be_bytes()); // data_reference_index
            body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
            for &(rel, len) in exts {
                body.extend_from_slice(&(base + rel).to_be_bytes());
                body.extend_from_slice(&len.to_be_bytes());
            }
        }
        full_box(b"iloc", 0, 0, &body)
    };

    let build_meta = |iloc: &[u8]| -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&hdlr);
        body.extend_from_slice(&pitm);
        body.extend_from_slice(iloc);
        body.extend_from_slice(&iinf);
        body.extend_from_slice(&iref);
        body.extend_from_slice(&iprp);
        full_box(b"meta", 0, 0, &body)
    };

    let meta0 = build_meta(&build_iloc(0));
    let mdat_content_offset = (ftyp.len() + meta0.len() + 8) as u32;
    let meta = build_meta(&build_iloc(mdat_content_offset));
    assert_eq!(meta.len(), meta0.len());
    let mdat = make_box(b"mdat", &mdat_payload);

    let mut file = Vec::new();
    file.extend_from_slice(&ftyp);
    file.extend_from_slice(&meta);
    file.extend_from_slice(&mdat);
    file
}

fn ispe_box(w: u32, h: u32) -> Vec<u8> {
    let mut b = Vec::with_capacity(8);
    b.extend_from_slice(&w.to_be_bytes());
    b.extend_from_slice(&h.to_be_bytes());
    full_box(b"ispe", 0, 0, &b)
}

fn colr_nclx_box(primaries: u16, transfer: u16, matrix: u16, full_range: bool) -> Vec<u8> {
    let mut b = Vec::with_capacity(11);
    b.extend_from_slice(b"nclx");
    b.extend_from_slice(&primaries.to_be_bytes());
    b.extend_from_slice(&transfer.to_be_bytes());
    b.extend_from_slice(&matrix.to_be_bytes());
    b.push(if full_range { 0x80 } else { 0x00 });
    make_box(b"colr", &b)
}

fn colr_prof_box() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"prof");
    b.extend_from_slice(b"dummy-icc-profile-payload");
    make_box(b"colr", &b)
}

fn auxc_alpha_box() -> Vec<u8> {
    full_box(b"auxC", 0, 0, b"urn:mpeg:hevc:2015:auxid:1\0")
}

fn clap_box(
    w_n: u32,
    w_d: u32,
    h_n: u32,
    h_d: u32,
    hoff_n: i32,
    hoff_d: u32,
    voff_n: i32,
    voff_d: u32,
) -> Vec<u8> {
    let mut b = Vec::with_capacity(32);
    b.extend_from_slice(&w_n.to_be_bytes());
    b.extend_from_slice(&w_d.to_be_bytes());
    b.extend_from_slice(&h_n.to_be_bytes());
    b.extend_from_slice(&h_d.to_be_bytes());
    b.extend_from_slice(&hoff_n.to_be_bytes());
    b.extend_from_slice(&hoff_d.to_be_bytes());
    b.extend_from_slice(&voff_n.to_be_bytes());
    b.extend_from_slice(&voff_d.to_be_bytes());
    make_box(b"clap", &b)
}

fn fast_backend() -> RustStillHevcEncoder {
    RustStillHevcEncoder::new(Effort::Fast)
        .with_sao(SaoMode::Off)
        .with_deblock(DeblockMode::Off)
}

/// Asymmetric 16x24 image (2x3 blocks of 8x8 with 6 distinct luma values)
/// so every one of the 8 D4 dihedral orientations is uniquely distinguishable.
fn asymmetric_pattern_image(w: u32, h: u32) -> Image {
    let block_vals = [25u8, 70, 115, 160, 205, 245];
    let mut luma = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let by = (y * 3 / h).min(2) as usize;
        for x in 0..w {
            let bx = (x * 2 / w).min(1) as usize;
            // Small gradient within each cell breaks any intra-cell symmetry too.
            let base = block_vals[by * 2 + bx];
            let v = base.saturating_add(((x % 8) + (y % 8)) as u8 / 4);
            luma.push(v);
        }
    }
    Image::from_luma8(&luma, w, h, ColorSpace::YCbCrBt709, false, 8)
}

fn solid_luma_image(w: u32, h: u32, value: u8, depth: u8) -> Image {
    let luma = vec![value; (w * h) as usize];
    Image::from_luma8(&luma, w, h, ColorSpace::YCbCrBt709, false, depth)
}

fn encode_heic_fast(image: Image, orientation: ImageOrientation) -> Vec<u8> {
    encode_heic_still_image(
        image,
        &fast_backend(),
        12,
        1,
        EncoderTuning::default(),
        HeicEncodeOptions {
            orientation,
            preserve_chroma: true,
            ..HeicEncodeOptions::default()
        },
    )
    .expect("encode_heic_still_image")
}

// ---------------------------------------------------------------------------
// 1. All 8 ImageOrientation variants + ISO/IEC 23008-12:2022 imir conformance
// ---------------------------------------------------------------------------

#[test]
fn all_eight_orientations_pixel_exact_and_miaf_conformant() {
    let (w, h) = (16u32, 24u32);
    let src = asymmetric_pattern_image(w, h);
    let normal_bytes = encode_heic_fast(src.clone(), ImageOrientation::Normal);
    assert!(extract_transform_boxes(&normal_bytes).is_empty());

    let base = decode_heic_to_frame(&normal_bytes).unwrap();
    assert_eq!((base.cropped_width(), base.cropped_height()), (w, h));

    let base_y = |x: u32, y: u32| -> u16 {
        base.y_plane[((base.crop_top + y) * base.width + (base.crop_left + x)) as usize]
    };

    // Sanity check: the 6 regions are strongly distinct so no accidental symmetry can pass.
    assert!(base_y(2, 2) + 30 < base_y(12, 2));
    assert!(base_y(12, 2) + 30 < base_y(2, 12));
    assert!(base_y(2, 12) + 30 < base_y(12, 12));
    assert!(base_y(12, 12) + 30 < base_y(2, 20));
    assert!(base_y(2, 20) + 30 < base_y(12, 20));

    let cases: &[(
        ImageOrientation,
        &[([u8; 4], u8)],
        (u32, u32),
        fn(u32, u32, u32, u32) -> (u32, u32),
    )] = &[
        (ImageOrientation::Normal, &[], (w, h), |dx, dy, _, _| {
            (dx, dy)
        }),
        (
            ImageOrientation::MirrorHorizontal,
            &[(*b"imir", 1)],
            (w, h),
            |dx, dy, w, _| (w - 1 - dx, dy),
        ),
        (
            ImageOrientation::Rotate180,
            &[(*b"irot", 2)],
            (w, h),
            |dx, dy, w, h| (w - 1 - dx, h - 1 - dy),
        ),
        (
            ImageOrientation::MirrorVertical,
            &[(*b"imir", 0)],
            (w, h),
            |dx, dy, _, h| (dx, h - 1 - dy),
        ),
        // MIAF §7.3.6.7 requires irot before imir.
        (
            ImageOrientation::Transpose,
            &[(*b"irot", 3), (*b"imir", 1)],
            (h, w),
            |dx, dy, _, _| (dy, dx),
        ),
        (
            ImageOrientation::Rotate90,
            &[(*b"irot", 3)],
            (h, w),
            |dx, dy, _, h| (dy, h - 1 - dx),
        ),
        (
            ImageOrientation::Transverse,
            &[(*b"irot", 1), (*b"imir", 1)],
            (h, w),
            |dx, dy, w, h| (w - 1 - dy, h - 1 - dx),
        ),
        (
            ImageOrientation::Rotate270,
            &[(*b"irot", 1)],
            (h, w),
            |dx, dy, w, _| (w - 1 - dy, dx),
        ),
    ];

    for &(orientation, expected_boxes, (exp_w, exp_h), map_to_src) in cases {
        let heic = encode_heic_fast(src.clone(), orientation);
        assert_eq!(
            extract_transform_boxes(&heic),
            expected_boxes,
            "emitted transform boxes mismatch for {orientation:?}"
        );

        let info = get_heic_image_info(&heic).unwrap();
        assert_eq!(
            (info.width, info.height),
            (exp_w, exp_h),
            "info dims mismatch for {orientation:?}"
        );

        let frame = decode_heic_to_frame(&heic).unwrap();
        assert_eq!(
            (frame.cropped_width(), frame.cropped_height()),
            (exp_w, exp_h),
            "decoded dims mismatch for {orientation:?}"
        );

        for dy in 0..exp_h {
            for dx in 0..exp_w {
                let got = frame.y_plane
                    [((frame.crop_top + dy) * frame.width + (frame.crop_left + dx)) as usize];
                let (sx, sy) = map_to_src(dx, dy, w, h);
                let want = base_y(sx, sy);
                assert_eq!(
                    got, want,
                    "{orientation:?} pixel mismatch at ({dx},{dy}) <- src({sx},{sy})"
                );
            }
        }
    }
}

#[test]
fn iso_23008_12_2022_imir_axis_0_is_vertical_and_axis_1_is_horizontal() {
    let (w, h) = (16u32, 24u32);
    let normal = encode_heic_fast(asymmetric_pattern_image(w, h), ImageOrientation::Normal);
    let base = decode_heic_to_frame(&normal).unwrap();
    let (hvcc, mdat) = extract_hvcc_and_mdat(&normal);

    for (axis, expect_vertical) in [(0u8, true), (1u8, false)] {
        let file = build_heif(
            1,
            &[SyntheticItem {
                id: 1,
                item_type: *b"hvc1",
                extents: vec![mdat.clone()],
            }],
            &[
                make_box(b"hvcC", &hvcc),
                ispe_box(w, h),
                make_box(b"imir", &[axis]),
            ],
            &[vec![(1, vec![(1, true), (2, true), (3, true)])]],
            &[],
        );
        let decoded = decode_heic_to_frame(&file).unwrap();
        for y in 0..h {
            for x in 0..w {
                let got = decoded.y_plane
                    [((decoded.crop_top + y) * decoded.width + (decoded.crop_left + x)) as usize];
                let (sx, sy) = if expect_vertical {
                    (x, h - 1 - y)
                } else {
                    (w - 1 - x, y)
                };
                let want = base.y_plane
                    [((base.crop_top + sy) * base.width + (base.crop_left + sx)) as usize];
                assert_eq!(
                    got, want,
                    "imir({axis}) pixel mismatch at ({x},{y}) <- ({sx},{sy})"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. DecodeRequest::decode_into matches decode() byte-for-byte
// ---------------------------------------------------------------------------

#[test]
fn bpg_decode_into_matches_decode_byte_for_byte() {
    let (w, h) = (17u32, 19u32);
    let rgb: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let x = (i % w) as u8;
            let y = (i / w) as u8;
            [
                x.wrapping_mul(13),
                y.wrapping_mul(11),
                x.wrapping_add(y).wrapping_mul(7),
            ]
        })
        .collect();
    let img = Image::from_rgb8(&rgb, w, h, ColorSpace::Srgb, false, 8);
    let bpg = encode_bpg(img, &fast_backend(), 24).expect("encode_bpg");
    let cfg = DecoderConfig::new();

    for layout in [
        PixelLayout::Rgb8,
        PixelLayout::Rgba8,
        PixelLayout::Bgr8,
        PixelLayout::Bgra8,
    ] {
        let expected = cfg.decode(&bpg, layout).expect("decode");
        let req_len = expected.data.len();

        // Exact-sized buffer
        let mut exact = vec![0xAAu8; req_len];
        let info = cfg
            .decode_request(&bpg)
            .with_output_layout(layout)
            .decode_into(&mut exact)
            .expect("decode_into exact");
        assert_eq!((info.width, info.height), (w, h));
        assert_eq!(exact, expected.data, "exact mismatch for {layout:?}");

        // Oversized buffer: trailing sentinel bytes must stay untouched and must not panic
        let mut oversized = vec![0x5Au8; req_len + 128];
        cfg.decode_request(&bpg)
            .with_output_layout(layout)
            .decode_into(&mut oversized)
            .expect("decode_into oversized");
        assert_eq!(&oversized[..req_len], expected.data.as_slice());
        assert!(oversized[req_len..].iter().all(|&b| b == 0x5A));

        // Too-small buffer must report BufferTooSmall
        let mut too_small = vec![0u8; req_len - 1];
        let err = cfg
            .decode_request(&bpg)
            .with_output_layout(layout)
            .decode_into(&mut too_small)
            .unwrap_err();
        match err {
            DecodeError::BufferTooSmall { required, actual } => {
                assert_eq!(required, req_len);
                assert_eq!(actual, req_len - 1);
            }
            other => panic!("expected BufferTooSmall, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Container conformance: multi-colr, multi-ipma, multi-extent iloc,
//    parallel grid, negative iovl, clap bounds, grid/bit-depth alpha, raw SPS
// ---------------------------------------------------------------------------

#[test]
fn multi_colr_trailing_icc_does_not_clobber_nclx() {
    let base = encode_heic_fast(solid_luma_image(16, 16, 128, 8), ImageOrientation::Normal);
    let (hvcc, mdat) = extract_hvcc_and_mdat(&base);

    let file = build_heif(
        1,
        &[SyntheticItem {
            id: 1,
            item_type: *b"hvc1",
            extents: vec![mdat],
        }],
        &[
            make_box(b"hvcC", &hvcc),
            ispe_box(16, 16),
            colr_nclx_box(9, 16, 9, false), // BT.2020, limited range
            colr_prof_box(),                // trailing ICC profile
        ],
        &[vec![(
            1,
            vec![(1, true), (2, true), (3, false), (4, false)],
        )]],
        &[],
    );

    let frame = decode_heic_to_frame(&file).unwrap();
    assert_eq!(frame.matrix_coeffs, 9);
    assert!(!frame.full_range);
}

#[test]
fn multi_ipma_merges_all_property_associations_for_item() {
    let (w, h) = (16u32, 24u32);
    let src = asymmetric_pattern_image(w, h);
    let normal = encode_heic_fast(src.clone(), ImageOrientation::Normal);
    let expected_mirror = encode_heic_fast(src, ImageOrientation::MirrorHorizontal);
    let expected_frame = decode_heic_to_frame(&expected_mirror).unwrap();
    let (hvcc, mdat) = extract_hvcc_and_mdat(&normal);

    // Put hvcC + ispe in ipma #1, and colr + imir(1) in ipma #2.
    let file = build_heif(
        1,
        &[SyntheticItem {
            id: 1,
            item_type: *b"hvc1",
            extents: vec![mdat],
        }],
        &[
            make_box(b"hvcC", &hvcc),
            ispe_box(w, h),
            colr_nclx_box(1, 1, 6, false),
            make_box(b"imir", &[1]),
        ],
        &[
            vec![(1, vec![(1, true), (2, true)])],
            vec![(1, vec![(3, false), (4, true)])],
        ],
        &[],
    );

    let frame = decode_heic_to_frame(&file).unwrap();
    assert_eq!(frame.matrix_coeffs, 6);
    assert!(!frame.full_range);
    assert_eq!(frame.y_plane, expected_frame.y_plane);
}

#[test]
fn multi_extent_iloc_concatenates_non_contiguous_extents() {
    let normal = encode_heic_fast(asymmetric_pattern_image(16, 24), ImageOrientation::Normal);
    let expected = decode_heic_to_frame(&normal).unwrap();
    let (hvcc, mdat) = extract_hvcc_and_mdat(&normal);
    assert!(mdat.len() >= 10);
    let split = mdat.len() / 2;

    let file = build_heif(
        1,
        &[SyntheticItem {
            id: 1,
            item_type: *b"hvc1",
            extents: vec![mdat[..split].to_vec(), mdat[split..].to_vec()],
        }],
        &[make_box(b"hvcC", &hvcc), ispe_box(16, 24)],
        &[vec![(1, vec![(1, true), (2, true)])]],
        &[],
    );

    let got = decode_heic_to_frame(&file).unwrap();
    assert_eq!(got.y_plane, expected.y_plane);
}

#[test]
fn parallel_streaming_grid_assembles_2x2_tiles_and_rejects_huge_dims() {
    let vals = [30u8, 95, 165, 230];
    let tiles: Vec<(Vec<u8>, Vec<u8>)> = vals
        .iter()
        .map(|&v| {
            let h = encode_heic_fast(solid_luma_image(16, 16, v, 8), ImageOrientation::Normal);
            extract_hvcc_and_mdat(&h)
        })
        .collect();

    // Valid 2x2 grid (32x32 output)
    let mut grid_desc = vec![0u8, 0u8, 1u8, 1u8]; // version=0, flags=0, rows-1=1, cols-1=1
    grid_desc.extend_from_slice(&32u16.to_be_bytes());
    grid_desc.extend_from_slice(&32u16.to_be_bytes());

    let items = vec![
        SyntheticItem {
            id: 1,
            item_type: *b"grid",
            extents: vec![grid_desc],
        },
        SyntheticItem {
            id: 2,
            item_type: *b"hvc1",
            extents: vec![tiles[0].1.clone()],
        },
        SyntheticItem {
            id: 3,
            item_type: *b"hvc1",
            extents: vec![tiles[1].1.clone()],
        },
        SyntheticItem {
            id: 4,
            item_type: *b"hvc1",
            extents: vec![tiles[2].1.clone()],
        },
        SyntheticItem {
            id: 5,
            item_type: *b"hvc1",
            extents: vec![tiles[3].1.clone()],
        },
    ];

    // Give each tile its own hvcC property to exercise per-tile hvcC handling too.
    let props = vec![
        ispe_box(32, 32),               // 1
        ispe_box(16, 16),               // 2
        make_box(b"hvcC", &tiles[0].0), // 3
        make_box(b"hvcC", &tiles[1].0), // 4
        make_box(b"hvcC", &tiles[2].0), // 5
        make_box(b"hvcC", &tiles[3].0), // 6
    ];
    let ipma = vec![
        (1, vec![(1, true)]),
        (2, vec![(2, true), (3, true)]),
        (3, vec![(2, true), (4, true)]),
        (4, vec![(2, true), (5, true)]),
        (5, vec![(2, true), (6, true)]),
    ];
    let refs = vec![SyntheticRef {
        ref_type: *b"dimg",
        from_id: 1,
        to_ids: vec![2, 3, 4, 5],
    }];

    let file = build_heif(1, &items, &props, &[ipma.clone()], &refs);
    let frame = decode_heic_to_frame(&file).unwrap();
    assert_eq!((frame.cropped_width(), frame.cropped_height()), (32, 32));
    for (idx, &expected_val) in vals.iter().enumerate() {
        let tx = (idx % 2) as u32 * 16 + 8;
        let ty = (idx / 2) as u32 * 16 + 8;
        let got = frame.get_y(tx, ty);
        assert!(
            (got as i32 - expected_val as i32).abs() <= 4,
            "tile {idx} sample at ({tx},{ty}): got {got}, expected ~{expected_val}"
        );
    }

    // Malicious huge 32-bit grid dimensions must fail cleanly with LimitExceeded (no panic/OOM).
    let mut huge_desc = vec![0u8, 1u8, 1u8, 1u8]; // flags=1 => 32-bit output dims
    huge_desc.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    huge_desc.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    let mut huge_items = items;
    huge_items[0].extents = vec![huge_desc];
    let huge_file = build_heif(1, &huge_items, &props, &[ipma], &refs);
    assert!(matches!(
        decode_heic_to_frame(&huge_file),
        Err(DecodeError::LimitExceeded(_))
    ));
}

#[test]
fn iovl_negative_offset_clips_source_and_rejects_overflow_canvas() {
    // Build a 16x16 tile whose left half is dark (~30) and right half is bright (~220).
    let mut tile_luma = Vec::with_capacity(16 * 16);
    for _y in 0..16 {
        for x in 0..16 {
            tile_luma.push(if x < 8 { 30 } else { 220 });
        }
    }
    let tile_img = Image::from_luma8(&tile_luma, 16, 16, ColorSpace::YCbCrBt709, false, 8);
    let tile_heic = encode_heic_fast(tile_img, ImageOrientation::Normal);
    let (hvcc, mdat) = extract_hvcc_and_mdat(&tile_heic);

    // ISO 23008-12 §6.6.2.4.2 ImageOverlay (flags=0 => 16-bit canvas & signed 16-bit offsets):
    // version(1) + flags(1) + 4 x u16 canvas_fill_value(8) + canvas_w(2) + canvas_h(2) + offsets.
    // Fill Y=0x4000 (scaled to 8-bit => 64), canvas = 16x16, offset = (-8, 0).
    // Because off_x = -8, columns 0..8 of the canvas must show the tile's RIGHT half (~220),
    // and columns 8..16 must show the canvas fill (~64).
    let mut iovl_desc = Vec::new();
    iovl_desc.extend_from_slice(&[0u8, 0u8]); // version=0, flags=0
    for v in [64u16 << 8, 32768, 32768, 65535] {
        iovl_desc.extend_from_slice(&v.to_be_bytes());
    }
    iovl_desc.extend_from_slice(&16u16.to_be_bytes()); // canvas_w
    iovl_desc.extend_from_slice(&16u16.to_be_bytes()); // canvas_h
    iovl_desc.extend_from_slice(&(-8i16).to_be_bytes()); // off_x = -8
    iovl_desc.extend_from_slice(&0i16.to_be_bytes()); // off_y = 0

    let items = vec![
        SyntheticItem {
            id: 1,
            item_type: *b"iovl",
            extents: vec![iovl_desc],
        },
        SyntheticItem {
            id: 2,
            item_type: *b"hvc1",
            extents: vec![mdat],
        },
    ];
    let props = vec![ispe_box(16, 16), make_box(b"hvcC", &hvcc)];
    let ipma = vec![(1, vec![(1, true)]), (2, vec![(1, true), (2, true)])];
    let refs = vec![SyntheticRef {
        ref_type: *b"dimg",
        from_id: 1,
        to_ids: vec![2],
    }];

    let file = build_heif(1, &items, &props, &[ipma.clone()], &refs);
    let frame = decode_heic_to_frame(&file).unwrap();
    assert_eq!((frame.cropped_width(), frame.cropped_height()), (16, 16));
    // Left half of canvas got tile's right half (~220), NOT tile's left half (~30)!
    assert!(
        frame.get_y(4, 8) > 190,
        "expected bright right half at x=4, got {}",
        frame.get_y(4, 8)
    );
    // Right half of canvas got ISO 23008-12 background fill (64).
    assert_eq!(frame.get_y(12, 8), 64);

    // Malicious huge 32-bit canvas in iovl must return LimitExceeded without panicking.
    let mut huge_iovl = vec![0u8, 1u8]; // version=0, flags=1 => 32-bit dims/offsets
    for v in [0u16; 4] {
        huge_iovl.extend_from_slice(&v.to_be_bytes());
    }
    huge_iovl.extend_from_slice(&u32::MAX.to_be_bytes());
    huge_iovl.extend_from_slice(&u32::MAX.to_be_bytes());
    huge_iovl.extend_from_slice(&0i32.to_be_bytes());
    huge_iovl.extend_from_slice(&0i32.to_be_bytes());
    let mut huge_items = items;
    huge_items[0].extents = vec![huge_iovl];
    let huge_file = build_heif(1, &huge_items, &props, &[ipma], &refs);
    assert!(matches!(
        decode_heic_to_frame(&huge_file),
        Err(DecodeError::LimitExceeded(_))
    ));
}

#[test]
fn malformed_clap_never_underflows_cropped_dimensions() {
    let base = encode_heic_fast(solid_luma_image(16, 16, 128, 8), ImageOrientation::Normal);
    let (hvcc, mdat) = extract_hvcc_and_mdat(&base);

    let malformed_claps = [
        clap_box(0, 1, 0, 1, 0, 1, 0, 1),
        clap_box(8, 1, 8, 1, i32::MAX, 1, i32::MAX, 1),
        clap_box(8, 1, 8, 1, i32::MIN, 1, i32::MIN, 1),
        clap_box(99_999, 1, 4, 1, 50_000, 1, -50_000, 1),
    ];

    for clap in malformed_claps {
        let file = build_heif(
            1,
            &[SyntheticItem {
                id: 1,
                item_type: *b"hvc1",
                extents: vec![mdat.clone()],
            }],
            &[make_box(b"hvcC", &hvcc), ispe_box(16, 16), clap],
            &[vec![(1, vec![(1, true), (2, true), (3, true)])]],
            &[],
        );
        let out = decode_heic(&file, PixelLayout::Rgba8).expect("malformed clap must not panic");
        assert!(out.width >= 1 && out.width <= 16);
        assert!(out.height >= 1 && out.height <= 16);
        assert_eq!(out.data.len(), (out.width * out.height * 4) as usize);
    }
}

#[test]
fn grid_alpha_inherits_primary_transform_and_rescales_bit_depth() {
    // Primary: 10-bit 16x32 image with Rotate90 (becomes 32x16).
    let primary_heic = encode_heic_fast(
        solid_luma_image(16, 32, 180, 10),
        ImageOrientation::Rotate90,
    );
    let (pri_hvcc, pri_mdat) = extract_hvcc_and_mdat(&primary_heic);

    // Alpha: 8-bit 2x1 vertical grid (2 rows x 1 col of 16x16 tiles = 16x32 pre-transform!):
    // top tile alpha = 40, bottom tile alpha = 250.
    // No transforms on alpha item itself — it must inherit primary's Rotate90 AND rescale 8-bit -> 10-bit!
    let alpha_top = encode_heic_fast(solid_luma_image(16, 16, 40, 8), ImageOrientation::Normal);
    let alpha_bot = encode_heic_fast(solid_luma_image(16, 16, 250, 8), ImageOrientation::Normal);
    let (a_hvcc, a_top_mdat) = extract_hvcc_and_mdat(&alpha_top);
    let (_, a_bot_mdat) = extract_hvcc_and_mdat(&alpha_bot);

    let mut alpha_grid_desc = vec![0u8, 0u8, 1u8, 0u8]; // rows-1=1 (2 rows), cols-1=0 (1 col)
    alpha_grid_desc.extend_from_slice(&16u16.to_be_bytes());
    alpha_grid_desc.extend_from_slice(&32u16.to_be_bytes());

    let items = vec![
        SyntheticItem {
            id: 1,
            item_type: *b"hvc1",
            extents: vec![pri_mdat],
        },
        SyntheticItem {
            id: 2,
            item_type: *b"grid",
            extents: vec![alpha_grid_desc],
        },
        SyntheticItem {
            id: 3,
            item_type: *b"hvc1",
            extents: vec![a_top_mdat],
        },
        SyntheticItem {
            id: 4,
            item_type: *b"hvc1",
            extents: vec![a_bot_mdat],
        },
    ];
    let props = vec![
        make_box(b"hvcC", &pri_hvcc), // 1
        ispe_box(16, 32),             // 2
        make_box(b"irot", &[3]),      // 3 (90 deg CW)
        auxc_alpha_box(),             // 4
        make_box(b"hvcC", &a_hvcc),   // 5
        ispe_box(16, 16),             // 6
    ];
    let ipma = vec![
        (1, vec![(1, true), (2, true), (3, true)]),
        (2, vec![(2, true), (4, true)]),
        (3, vec![(5, true), (6, true)]),
        (4, vec![(5, true), (6, true)]),
    ];
    let refs = vec![
        SyntheticRef {
            ref_type: *b"auxl",
            from_id: 2,
            to_ids: vec![1],
        },
        SyntheticRef {
            ref_type: *b"dimg",
            from_id: 2,
            to_ids: vec![3, 4],
        },
    ];

    let file = build_heif(1, &items, &props, &[ipma], &refs);
    let rgba = decode_heic(&file, PixelLayout::Rgba8).unwrap();
    assert_eq!((rgba.width, rgba.height), (32, 16));

    // After Rotate90 CW of 16x32:
    // bottom tile (y=16..32 in pre-transform, alpha ~250) maps to LEFT half (x=0..16).
    // top tile (y=0..16 in pre-transform, alpha ~40) maps to RIGHT half (x=16..32).
    let left_alpha = rgba.data[(8 * 32 + 4) * 4 + 3];
    let right_alpha = rgba.data[(8 * 32 + 24) * 4 + 3];
    assert!(
        left_alpha >= 240,
        "8-bit alpha ~250 on 10-bit primary must rescale to ~250 (not ~62); got {left_alpha}"
    );
    assert!(
        (right_alpha as i32 - 40).abs() <= 6,
        "rotated top tile alpha expected ~40 at right half, got {right_alpha}"
    );
}

/// Reconstruct an Annex-B HEVC stream from an `hvcC` payload and 4-byte length-prefixed `mdat`.
fn hvcc_and_mdat_to_annexb(hvcc: &[u8], mdat: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let num_arrays = hvcc[22];
    let mut pos = 23;
    for _ in 0..num_arrays {
        pos += 1; // nal type
        let num_nalus = u16::from_be_bytes([hvcc[pos], hvcc[pos + 1]]);
        pos += 2;
        for _ in 0..num_nalus {
            let len = u16::from_be_bytes([hvcc[pos], hvcc[pos + 1]]) as usize;
            pos += 2;
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&hvcc[pos..pos + len]);
            pos += len;
        }
    }
    let mut mpos = 0;
    while mpos + 4 <= mdat.len() {
        let len = u32::from_be_bytes([mdat[mpos], mdat[mpos + 1], mdat[mpos + 2], mdat[mpos + 3]])
            as usize;
        mpos += 4;
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&mdat[mpos..mpos + len]);
        mpos += len;
    }
    out
}

#[test]
fn raw_hevc_fallback_info_reads_actual_bit_depth_and_chroma_from_sps() {
    let rgb = vec![120u8; 16 * 16 * 3];
    let img = Image::from_rgb8(&rgb, 16, 16, ColorSpace::YCbCrBt709, false, 10);
    assert_eq!(img.chroma_format, ChromaFormat::Yuv444);
    let heic = encode_heic_fast(img, ImageOrientation::Normal);
    let (hvcc, mdat) = extract_hvcc_and_mdat(&heic);
    let annexb = hvcc_and_mdat_to_annexb(&hvcc, &mdat);

    // Put raw Annex-B HEVC directly in item 1 WITHOUT any hvcC property.
    let file = build_heif(
        1,
        &[SyntheticItem {
            id: 1,
            item_type: *b"hvc1",
            extents: vec![annexb],
        }],
        &[ispe_box(16, 16)],
        &[vec![(1, vec![(1, true)])]],
        &[],
    );

    let info = get_heic_image_info(&file).unwrap();
    assert_eq!((info.width, info.height), (16, 16));
    assert_eq!(info.bit_depth, 10);
    assert_eq!(info.chroma_format, 3);
}

#[test]
fn malformed_iloc_v2_short_and_zero_size_extents_return_err_not_panic() {
    // Minimal HEIF container with an 8-byte iloc version=2 box (truncated before 4-byte item_count).
    let ftyp = make_box(b"ftyp", b"mif1\0\0\0\0mif1heic");
    let hdlr = full_box(b"hdlr", 0, 0, &[0u8; 21]);
    let short_iloc_v2 = full_box(b"iloc", 2, 0, &[0x44, 0x00, 0x00, 0x01]);
    let meta = full_box(
        b"meta",
        0,
        0,
        &[hdlr.as_slice(), short_iloc_v2.as_slice()].concat(),
    );
    let file = [ftyp.as_slice(), meta.as_slice()].concat();
    assert!(decode_heic(&file, PixelLayout::Rgb8).is_err());

    // Malformed iloc v0 with zero-sized extent fields (offset_size=0, length_size=0) claiming 65535 extents.
    let mut bad_iloc_body = vec![0x00, 0x00]; // offset_size=0, length_size=0, base_offset_size=0
    bad_iloc_body.extend_from_slice(&1u16.to_be_bytes()); // item_count=1
    bad_iloc_body.extend_from_slice(&1u16.to_be_bytes()); // item_id=1
    bad_iloc_body.extend_from_slice(&0u16.to_be_bytes()); // data_ref_idx=0
    bad_iloc_body.extend_from_slice(&u16::MAX.to_be_bytes()); // extent_count=65535
    let bad_iloc = full_box(b"iloc", 0, 0, &bad_iloc_body);
    let meta2 = full_box(
        b"meta",
        0,
        0,
        &[hdlr.as_slice(), bad_iloc.as_slice()].concat(),
    );
    let file2 = [ftyp.as_slice(), meta2.as_slice()].concat();
    assert!(decode_heic(&file2, PixelLayout::Rgb8).is_err());
}
