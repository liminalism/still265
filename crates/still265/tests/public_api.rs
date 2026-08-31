use still265::{
    ColorSpace, Effort, HeicEncodeOptions, Image, PixelLayout, RustStillHevcEncoder, decode_bpg,
    decode_heic, encode_bpg, encode_heic,
};

fn image() -> Image {
    let (width, height) = (17, 19);
    let rgb: Vec<u8> = (0..width * height)
        .flat_map(|i| {
            let x = (i % width) as u8;
            let y = (i / width) as u8;
            [
                x.wrapping_mul(11),
                y.wrapping_mul(9),
                x.wrapping_add(y).wrapping_mul(7),
            ]
        })
        .collect();
    Image::from_rgb8(&rgb, width, height, ColorSpace::YCbCrBt709, false, 8)
}

#[test]
fn top_level_bpg_and_heic_helpers_round_trip() {
    let encoder = RustStillHevcEncoder::new(Effort::Fast);

    let bpg = encode_bpg(image(), &encoder, 28).expect("BPG encode succeeds");
    let bpg_decoded = decode_bpg(&bpg, PixelLayout::Rgba8).expect("BPG decode succeeds");
    assert_eq!((bpg_decoded.width, bpg_decoded.height), (17, 19));

    let heic = encode_heic(image(), &encoder, 28, HeicEncodeOptions::default())
        .expect("HEIC encode succeeds");
    let heic_decoded = decode_heic(&heic, PixelLayout::Rgba8).expect("HEIC decode succeeds");
    assert_eq!((heic_decoded.width, heic_decoded.height), (17, 19));
}
