use still265::backend::RustStillHevcEncoder;
use still265::internal::bpg_decode::heic::{decode_heic_to_frame, get_heic_image_info};
use still265::internal::bpg_encode::EncoderTuning;
use still265::internal::bpg_encode::heic::{
    HeicEncodeOptions, ImageOrientation, encode_heic_still_image,
};
use still265::internal::bpg_image::{ChromaFormat, ColorSpace, Image};
use still265::{DeblockMode, Effort, SaoMode};

fn image(chroma: ChromaFormat, depth: u8) -> Image {
    rgb_image(ColorSpace::YCbCrBt709, chroma, depth)
}

fn rgb_image(color: ColorSpace, chroma: ChromaFormat, depth: u8) -> Image {
    let (w, h) = (17u32, 19u32);
    if chroma == ChromaFormat::Gray {
        let pixels: Vec<u8> = (0..w * h)
            .map(|i| ((i % w) as u8).wrapping_mul(11).wrapping_add((i / w) as u8))
            .collect();
        return Image::from_luma8(&pixels, w, h, color, false, depth);
    }
    let pixels: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let x = (i % w) as u8;
            let y = (i / w) as u8;
            [
                x.wrapping_mul(11),
                y.wrapping_mul(9),
                x.wrapping_add(y).wrapping_mul(7),
            ]
        })
        .collect();
    let mut image = Image::from_rgb8(&pixels, w, h, color, false, depth);
    match chroma {
        ChromaFormat::Yuv420 => image.subsample_to_420(1),
        ChromaFormat::Yuv422 => image.subsample_to_422(1),
        ChromaFormat::Yuv444 => {}
        ChromaFormat::Gray => unreachable!(),
    }
    image
}

#[test]
fn heic_round_trips_supported_color_matrix_and_crops_padding() {
    let backend = RustStillHevcEncoder::new(Effort::Fast)
        .with_sao(SaoMode::Off)
        .with_deblock(DeblockMode::On);
    for depth in [8, 10, 12] {
        for chroma in [
            ChromaFormat::Gray,
            ChromaFormat::Yuv420,
            ChromaFormat::Yuv422,
            ChromaFormat::Yuv444,
        ] {
            let bytes = encode_heic_still_image(
                image(chroma, depth),
                &backend,
                28,
                1,
                EncoderTuning::default(),
                HeicEncodeOptions {
                    preserve_chroma: true,
                    ..HeicEncodeOptions::default()
                },
            )
            .unwrap();
            let info = get_heic_image_info(&bytes).unwrap();
            let frame = decode_heic_to_frame(&bytes).unwrap();
            assert_eq!((info.width, info.height), (17, 19));
            assert_eq!((frame.cropped_width(), frame.cropped_height()), (17, 19));
            assert_eq!(info.bit_depth, depth);
            assert_eq!(
                info.chroma_format,
                match chroma {
                    ChromaFormat::Yuv420 => 1,
                    ChromaFormat::Yuv422 => 2,
                    ChromaFormat::Yuv444 => 3,
                    ChromaFormat::Gray => 0,
                }
            );
        }
    }
}

#[test]
fn heic_reports_thumbnail_and_metadata_items() {
    let backend = RustStillHevcEncoder::new(Effort::Fast);
    let bytes = encode_heic_still_image(
        image(ChromaFormat::Yuv420, 8),
        &backend,
        30,
        1,
        EncoderTuning::default(),
        HeicEncodeOptions {
            thumbnail: Some(image(ChromaFormat::Yuv420, 8)),
            exif: Some(b"II*\0test".to_vec()),
            xmp: Some(b"<x:xmpmeta/>".to_vec()),
            orientation: ImageOrientation::Rotate90,
            ..HeicEncodeOptions::default()
        },
    )
    .unwrap();
    let info = get_heic_image_info(&bytes).unwrap();
    assert!(info.has_thumbnail);
    assert!(info.has_exif);
    assert!(info.has_xmp);
    assert_eq!((info.width, info.height), (19, 17));
    let frame = decode_heic_to_frame(&bytes).unwrap();
    assert_eq!((frame.cropped_width(), frame.cropped_height()), (19, 17));
}

fn encode(image: Image, options: HeicEncodeOptions) -> Vec<u8> {
    let backend = RustStillHevcEncoder::new(Effort::Fast);
    encode_heic_still_image(image, &backend, 28, 1, EncoderTuning::default(), options).unwrap()
}

fn ftyp_brands(bytes: &[u8]) -> ([u8; 4], Vec<[u8; 4]>) {
    assert!(bytes.len() >= 16);
    let size = u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as usize;
    assert_eq!(&bytes[4..8], b"ftyp");
    assert!(size >= 16 && size <= bytes.len());
    let major = bytes[8..12].try_into().unwrap();
    let mut compatible = Vec::new();
    let mut off = 16;
    while off + 4 <= size {
        compatible.push(bytes[off..off + 4].try_into().unwrap());
        off += 4;
    }
    (major, compatible)
}

fn assert_brand(bytes: &[u8], major: &[u8; 4], compatible: &[[u8; 4]]) {
    let (got_major, got_compat) = ftyp_brands(bytes);
    assert_eq!(&got_major, major);
    assert_eq!(got_compat, compatible);
}

fn nclx_colour(bytes: &[u8]) -> (u16, u16, u16, u8) {
    let pos = bytes
        .windows(4)
        .position(|w| w == b"nclx")
        .expect("colr nclx");
    let c = &bytes[pos..];
    (
        u16::from_be_bytes([c[4], c[5]]),
        u16::from_be_bytes([c[6], c[7]]),
        u16::from_be_bytes([c[8], c[9]]),
        c[10],
    )
}

#[test]
fn heic_defaults_ycbcr_444_to_420_and_brands_heic() {
    let bytes = encode(image(ChromaFormat::Yuv444, 8), HeicEncodeOptions::default());
    let info = get_heic_image_info(&bytes).unwrap();
    assert_eq!(info.chroma_format, 1);
    assert_eq!((info.width, info.height), (17, 19));
    assert_brand(&bytes, b"heic", &[*b"mif1", *b"heic"]);
    let frame = decode_heic_to_frame(&bytes).unwrap();
    assert_eq!(frame.matrix_coeffs, 1);
    assert!(frame.full_range);
    assert_eq!(nclx_colour(&bytes), (1, 1, 1, 0x80));
}

#[test]
fn heic_brands_follow_chroma_and_bit_depth() {
    let heix = encode(
        image(ChromaFormat::Yuv420, 10),
        HeicEncodeOptions::default(),
    );
    assert_eq!(get_heic_image_info(&heix).unwrap().bit_depth, 10);
    assert_eq!(get_heic_image_info(&heix).unwrap().chroma_format, 1);
    assert_brand(&heix, b"heix", &[*b"mif1", *b"heix"]);

    let keep = HeicEncodeOptions {
        preserve_chroma: true,
        ..HeicEncodeOptions::default()
    };
    let y444 = encode(image(ChromaFormat::Yuv444, 8), keep);
    assert_eq!(get_heic_image_info(&y444).unwrap().chroma_format, 3);
    assert_brand(&y444, b"mif1", &[*b"mif1"]);

    let y422 = encode(image(ChromaFormat::Yuv422, 8), HeicEncodeOptions::default());
    assert_eq!(get_heic_image_info(&y422).unwrap().chroma_format, 2);
    assert_brand(&y422, b"mif1", &[*b"mif1"]);

    let twelve = encode(
        image(ChromaFormat::Yuv420, 12),
        HeicEncodeOptions::default(),
    );
    assert_brand(&twelve, b"mif1", &[*b"mif1"]);
    let gray = encode(image(ChromaFormat::Gray, 8), HeicEncodeOptions::default());
    assert_eq!(get_heic_image_info(&gray).unwrap().chroma_format, 0);
    assert_brand(&gray, b"mif1", &[*b"mif1"]);
}

#[test]
fn heic_srgb_signals_iec_transfer_and_bt709_matrix() {
    let bytes = encode(
        rgb_image(ColorSpace::Srgb, ChromaFormat::Yuv444, 8),
        HeicEncodeOptions::default(),
    );
    assert_eq!(get_heic_image_info(&bytes).unwrap().chroma_format, 1);
    assert_brand(&bytes, b"heic", &[*b"mif1", *b"heic"]);
    assert_eq!(nclx_colour(&bytes), (1, 13, 1, 0x80));
    let frame = decode_heic_to_frame(&bytes).unwrap();
    assert_eq!(frame.matrix_coeffs, 1);
    assert!(frame.full_range);

    let bt709 = encode(image(ChromaFormat::Yuv420, 8), HeicEncodeOptions::default());
    assert_eq!(nclx_colour(&bt709), (1, 1, 1, 0x80));

    let mut limited = rgb_image(ColorSpace::YCbCr, ChromaFormat::Yuv420, 8);
    limited.limited_range = true;
    let limited_bytes = encode(limited, HeicEncodeOptions::default());
    assert_eq!(nclx_colour(&limited_bytes), (6, 6, 6, 0));
    let frame = decode_heic_to_frame(&limited_bytes).unwrap();
    assert_eq!(frame.matrix_coeffs, 6);
    assert!(!frame.full_range);

    let rgb = encode(
        rgb_image(ColorSpace::Rgb, ChromaFormat::Yuv444, 8),
        HeicEncodeOptions::default(),
    );
    assert_eq!(get_heic_image_info(&rgb).unwrap().chroma_format, 3);
    assert_brand(&rgb, b"mif1", &[*b"mif1"]);
    assert_eq!(nclx_colour(&rgb), (1, 13, 0, 0x80));
    let frame = decode_heic_to_frame(&rgb).unwrap();
    assert_eq!(frame.matrix_coeffs, 0);
    assert!(frame.full_range);
}
