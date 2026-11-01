# still265

A Rust-native HEVC/H.265 still-image codec for HEIC and BPG.

[![crates.io](https://img.shields.io/crates/v/still265.svg)](https://crates.io/crates/still265)
[![docs.rs](https://docs.rs/still265/badge.svg)](https://docs.rs/still265)
[![License: GPL-2.0-or-later](https://img.shields.io/badge/license-GPL--2.0--or--later-blue.svg)](#license-and-patents)

`still265` encodes individual images using HEVC intra prediction and writes them as HEIC or BPG files. It also includes a Rust-native decoder for supported HEVC still images in HEIC/HEIF and BPG containers. The codec is implemented in Rust: no system `libheif`, `libx265`, `libde265`, `libbpg`, CMake, or C/C++ codec build is required.

The library targets image applications, conversion tools, and archival workflows that want direct control over HEVC still-image encoding without a native codec dependency. It is not a video encoder or a complete implementation of every HEIF feature.

## Features

- HEIC and BPG output: encode a single still image into either container, with raw HEVC/Annex B access for advanced integrations.
- HEVC intra encoder: 35 intra-prediction modes, rate-distortion mode selection, transform trees, quantization/RDOQ, CABAC, deblocking, and Sample Adaptive Offset (SAO).
- Quality and speed controls: `fast`, `slow` (default), and `placebo` effort levels; constant-QP encoding; optional adaptive quantization, including a measured two-pass mode.
- Pixel formats: grayscale and 4:2:0, 4:2:2, or 4:4:4 chroma; 8-, 10-, and 12-bit encoding paths.
- HEIC metadata: writes color-description properties, display orientation, and optional EXIF/XMP and thumbnail items.
- Still-image decoding: read supported BPG/HEIC/HEIF images into RGB, RGBA, BGR, or BGRA pixels, or access decoded planar frames.
- Portable implementation: Rust codec code, with portable SIMD and platform-specific acceleration where available; no native HEVC library to install or link.

## Quick start

### Command-line tool

The repository includes a CLI whose installed executable is named `bpgenc` for historical compatibility; despite its name, it can encode HEIC as well as BPG.

Build and install from the repository (Rust 1.97 or newer):

```sh
git clone https://github.com/liminalism/still265.git
cd still265
cargo install --path crates/bpg-tools --bin bpgenc
```

Convert a PNG to HEIC, then decode it:

```sh
bpgenc photo.png -o photo.heic --color-space srgb
bpgenc decode photo.heic -o decoded.png
```

For JPEG inputs, the default BT.601 YCbCr handling is intended to preserve the common JPEG color path. For standard sRGB PNG inputs, select `--color-space srgb` explicitly.

Encode a BPG file instead:

```sh
bpgenc photo.png -o photo.bpg --color-space srgb
```

The output extension chooses the container automatically (`.heic`/`.heif` for HEIC; otherwise BPG), or you can override it using `--container heic` or `--container bpg`.

The original explicit-subcommand interface is also available as `bpg-tools encode ...` and `bpg-tools decode ...` when built from the workspace.

### Rust library

Add the published crate:

```toml
[dependencies]
still265 = "0.6.1"
```

Encode an RGB image to HEIC and decode it back:

```rust
use still265::{
    decode_heic, encode_heic, ColorSpace, Effort, HeicEncodeOptions,
    Image, PixelLayout, RustStillHevcEncoder,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (2, 2);
    let rgb = [
        255, 0, 0,    0, 255, 0,
        0, 0, 255,    255, 255, 255,
    ];

    let image = Image::from_rgb8(&rgb, width, height, ColorSpace::Srgb, false, 8);
    let encoder = RustStillHevcEncoder::new(Effort::Slow);

    // HEVC constant quantizer: lower QP generally means better quality and larger files.
    let heic = encode_heic(image, &encoder, 28, HeicEncodeOptions::default())?;
    std::fs::write("photo.heic", &heic)?;

    let decoded = decode_heic(&heic, PixelLayout::Rgba8)?;
    assert_eq!((decoded.width, decoded.height), (width, height));
    println!("Decoded {}×{} image", decoded.width, decoded.height);
    Ok(())
}
```

For BPG, use `encode_bpg(image, &encoder, qp)` and `decode_bpg(&bytes, layout)`. The `Image` type also accepts 16-bit RGB/luma samples and planar YCbCr input. For HEIC, `get_heic_image_info()` reads basic image information without decoding the picture, and `decode_heic_thumbnail()` decodes an embedded thumbnail when one is present.

See the [API documentation](https://docs.rs/still265) for the encoder settings, decode limits, pixel layouts, and advanced raw-HEVC interfaces.

## Encoding options

The CLI exposes the most common controls directly:

| Option | Behavior |
| --- | --- |
| `--qp 0..51` | HEVC constant quantizer. Default: `28`; lower usually means higher quality/larger files. |
| `--effort fast\|slow\|placebo` | Encoder search budget. Default: `slow`; `placebo` is primarily for experimentation. |
| `--format gray\|420\|422\|444` | Chroma format; grayscale inputs are detected automatically when omitted. |
| `--bit-depth 8\|10\|12` | Output sample precision. Higher precision is useful with genuine high-bit-depth input. |
| `--aq` | Enable the recommended measured two-pass adaptive-quantization mode; disabled by default. |
| `--target-size BYTES` / `--target-bpp VALUE` | Search across QP values for a size target. This requires multiple full encodes. |
| `--color-space srgb\|ycbcr\|bt709\|bt2020\|rgb\|ycgco` | Specify color interpretation/signaling; `srgb` is appropriate for ordinary sRGB PNGs. |
| `--no-sao` / `--no-deblock` | Disable in-loop filters, which are normally enabled. |
| `--no-thumbnail` / `--strip-metadata` | Omit the CLI's HEIC thumbnail or source EXIF/XMP. |

For example, enable adaptive quantization or request a target output size:

```sh
bpgenc photo.png -o photo.heic --color-space srgb --effort slow --aq
bpgenc photo.png -o smaller.heic --color-space srgb --target-size 200000
```

HEIC compatibility: The default library HEIC path converts YCbCr-family 4:4:4 input to 4:2:0 for broader device compatibility. `HeicEncodeOptions::preserve_chroma` keeps 4:4:4, while RGB/YCgCo input also remains 4:4:4. These less common profiles are written under the generic `mif1` brand rather than being mislabeled as ordinary `heic`, and may not work with phone hardware decoders.

Metadata: `HeicEncodeOptions` can attach caller-supplied EXIF, XMP, display orientation, and an already-prepared thumbnail. The library does not automatically read metadata from source files, resize the input image, or generate thumbnails; those conveniences are provided by the CLI for supported source images.

## Supported formats and limitations

| Capability | Status |
| --- | --- |
| HEIC single-image encoding | Supported: HEVC intra with item-based HEIF container |
| BPG encoding | Supported |
| HEIC/HEIF and BPG still decoding | Supported for the implemented container and intra-bitstream feature set |
| Grayscale, 4:2:0, 4:2:2, 4:4:4 | Supported in the codec; device compatibility varies |
| 8-, 10-, 12-bit images | Supported encoding paths; test the intended decoder/device |
| EXIF, XMP, orientation, thumbnails | HEIC writing supported via options; CLI can copy supported metadata and generate a thumbnail |
| Alpha-channel encoding | Not supported |
| Lossless HEVC encoding | Not supported |
| Video, inter frames, animation, image sequences | Not supported |
| CRF, ABR, VBV, video-style lookahead | Not supported; the CLI offers a repeated-encode size search instead |
| Complete HEIF/HDR and ICC color management | Not supported |

The decoder interprets supported YCbCr matrix and range information, but does not currently apply embedded ICC profiles or fully honor color primaries and transfer functions. It is not a substitute for a color-managed HEIF implementation when accurate wide-gamut or HDR display is essential.

Other practical considerations:

- HEVC encoding is computationally intensive. Memory usage and latency increase substantially with image resolution, bit depth, and effort level.
- `still265` does not use hardware HEVC encode/decode APIs. Performance varies with image content, CPU and settings; `slow` emphasizes compression decisions over minimum latency.
- HEIC has substantially broader application support than BPG, but available HEIC decoders differ in their support for unusual chroma formats and profiles. BPG is primarily useful where you control the reader or the conversion pipeline.
- HEVC is lossy at ordinary QP settings. A higher output bit depth does not recover precision from an 8-bit source.

## How it works

```text
RGB / luma / planar YCbCr
            │
            ▼
Color conversion and optional chroma subsampling
            │
            ▼
     HEVC intra encoder
  prediction · transforms · RDOQ · CABAC
         deblock · SAO
            │
            ▼
     HEVC bitstream
       ┌────┴────┐
       ▼         ▼
  HEIC writer  BPG writer
       │         │
       ▼         ▼
  .heic/.heif   .bpg
```

The encoder implements an all-intra still-picture path inspired by x265. It uses rate-distortion decisions to select prediction and transform structure; effort settings alter search work rather than switching to an unrelated encoder. The implementation includes wavefront-oriented scheduling and SIMD-accelerated primitives, with benchmark/debugging controls available for developers. Advanced callers can use the exported `HevcEncoder` interface to work with raw HEVC bitstreams rather than a complete image container.

The published `still265` crate includes its internal HEVC decoder, image conversion, BPG parser/writer, and HEIF support; these do not require separate, unpublished crates. The repository also contains the `bpg-tools` CLI and a small JPEG writer used by its decode-output paths.

## Building and testing

Requires a Rust toolchain compatible with Rust 1.97+.

```sh
git clone https://github.com/liminalism/still265.git
cd still265
cargo build --release
cargo test --workspace --release
```

To build only the command-line executable:

```sh
cargo build --release -p bpg-tools --bin bpgenc
# Executable: target/release/bpgenc (or bpgenc.exe on Windows)
```

The normal release profile uses thin LTO. An additional fat-LTO profile is available for controlled benchmarking:

```sh
cargo build --profile release-lto -p bpg-tools --bin bpgenc
```

For reproducible performance comparisons, use the same input images, output color/chroma format, QP or equal-quality target, CPU/thread settings, and build profile. Equal nominal quality values across unrelated encoders are not necessarily equivalent, and a same-QP comparison alone does not establish equal visual quality or compression efficiency.

## License and patents

`still265` is licensed under GPL-2.0-or-later. It includes translated portions of the GPL-licensed x265 implementation. Although the codec is built in Rust and does not link a C/C++ encoder, it is not an MIT- or Apache-licensed alternative. Review the GPL's conditions before integrating it into a redistributed application, especially a closed-source product.

HEVC/H.265 technology may also be subject to patent licensing requirements, depending on jurisdiction and use. The software's copyright license does not itself grant all potentially necessary patent rights.

For background on the formats and codec: [HEIF/HEIC](https://en.wikipedia.org/wiki/High_Efficiency_Image_File_Format), [BPG](https://bellard.org/bpg/), and [x265](https://github.com/videolan/x265).
