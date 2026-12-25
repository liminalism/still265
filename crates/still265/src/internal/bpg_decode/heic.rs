//! HEIC/HEIF still-image decode path.
//!
//! Ported from the `heic-decoder-rs` library (the same HEVC decoder used by
//! `bpg-hevc-decode`). The HEIF container parser is self-contained here;
//! the actual HEVC bitstream decode is delegated to
//! [`crate::internal::bpg_hevc_decode::hevc`].
//!
//! # Public API
//!
//! * [`get_heic_image_info`] — parse HEIF container metadata only
//! * [`decode_heic_to_frame`] — decode to raw YCbCr [`DecodedFrame`]
//! * [`decode_heic`] — decode to interleaved pixel data (RGB/RGBA/BGR/BGRA)
//! * [`decode_heic_thumbnail`] — decode embedded thumbnail when present
//!
//! All functions return [`DecodeError`](crate::internal::bpg_decode::DecodeError).

use std::borrow::Cow;
use std::str;
use std::string::{String, ToString};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::vec::Vec;

pub use crate::internal::bpg_hevc_decode::DecodedFrame;
use crate::internal::bpg_hevc_decode::{HevcError, heif::HevcDecoderConfig, hevc};

use crate::internal::bpg_decode::{DecodeError, DecodeOutput, Limits, PixelLayout};

/// Default safety bounds for HEIC grid/overlay canvases to prevent OOM or
/// integer-overflow panics on malformed containers.
const DEFAULT_HEIC_LIMITS: Limits = Limits {
    max_width: Some(32_768),
    max_height: Some(32_768),
    max_pixels: Some(256 * 1024 * 1024),
    max_memory_bytes: Some(2 * 1024 * 1024 * 1024),
};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Metadata extracted from a HEIC/HEIF file without full decode.
#[derive(Debug, Clone, Copy)]
pub struct HeicImageInfo {
    /// Width of the primary image in pixels.
    pub width: u32,
    /// Height of the primary image in pixels.
    pub height: u32,
    /// Whether the primary image has an alpha channel.
    pub has_alpha: bool,
    /// Luma bit depth.
    pub bit_depth: u8,
    /// Chroma format: 0 = mono, 1 = 4:2:0, 2 = 4:2:2, 3 = 4:4:4.
    pub chroma_format: u8,
    /// Whether the file contains an embedded EXIF block.
    pub has_exif: bool,
    /// Whether the file contains embedded XMP metadata.
    pub has_xmp: bool,
    /// Whether the file contains an embedded thumbnail image.
    pub has_thumbnail: bool,
}

// ---------------------------------------------------------------------------
// ISOBMFF / HEIF container types (local — not re-exported)
// ---------------------------------------------------------------------------

/// Four-character code identifying a box type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FourCC(pub [u8; 4]);

impl FourCC {
    const FTYP: Self = Self(*b"ftyp");
    const META: Self = Self(*b"meta");
    const PITM: Self = Self(*b"pitm");
    const ILOC: Self = Self(*b"iloc");
    const IINF: Self = Self(*b"iinf");
    const INFE: Self = Self(*b"infe");
    const IPRP: Self = Self(*b"iprp");
    const IPCO: Self = Self(*b"ipco");
    const IPMA: Self = Self(*b"ipma");
    const ISPE: Self = Self(*b"ispe");
    const HVCC: Self = Self(*b"hvcC");
    const HVCB: Self = Self(*b"hvcB");
    const COLR: Self = Self(*b"colr");
    const CLAP: Self = Self(*b"clap");
    const IROT: Self = Self(*b"irot");
    const IMIR: Self = Self(*b"imir");
    const AUXC: Self = Self(*b"auxC");
    const IREF: Self = Self(*b"iref");
    const IDAT: Self = Self(*b"idat");
    const DIMG: Self = Self(*b"dimg");
    const AUXL: Self = Self(*b"auxl");
    const THMB: Self = Self(*b"thmb");

    fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() >= 4 {
            Some(Self([b[0], b[1], b[2], b[3]]))
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Box iterator
// ---------------------------------------------------------------------------

struct BoxIter<'a> {
    data: &'a [u8],
    offset: usize,
}

struct IsobmffBox<'a> {
    box_type: FourCC,
    content: &'a [u8],
}

impl<'a> BoxIter<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }
}

impl<'a> Iterator for BoxIter<'a> {
    type Item = IsobmffBox<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset + 8 > self.data.len() {
            return None;
        }
        let data = &self.data[self.offset..];
        let size_32 = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let box_type = FourCC::from_bytes(&data[4..8])?;

        let (size, header_size): (u64, usize) = if size_32 == 1 {
            if data.len() < 16 {
                return None;
            }
            let ext = u64::from_be_bytes([
                data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
            ]);
            (ext, 16)
        } else if size_32 == 0 {
            ((self.data.len() - self.offset) as u64, 8)
        } else {
            (size_32 as u64, 8)
        };

        let size_usize = usize::try_from(size).ok()?;
        if size_usize < header_size {
            return None;
        }
        let box_end = self.offset.checked_add(size_usize)?;
        if box_end > self.data.len() {
            return None;
        }

        let content = &data[header_size..size_usize];
        self.offset = box_end;
        Some(IsobmffBox { box_type, content })
    }
}

// ---------------------------------------------------------------------------
// Parsed container structs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ItemLocation {
    item_id: u32,
    construction_method: u8,
    base_offset: u64,
    extents: Vec<(u64, u64)>,
}

#[derive(Debug, Clone)]
struct ItemInfo {
    item_id: u32,
    item_type: FourCC,
    content_type: String,
}

/// HEVC decoder configuration from an hvcC box.
/// Carries the full set of hvcC fields so grid/overlay paths can read
/// chroma_format and bit_depth without decoding a tile first, while sharing
/// the parsed `HevcDecoderConfig` across tiles without per-tile cloning.
#[derive(Debug, Clone)]
struct HvcCConfig {
    pub chroma_format: u8,
    pub bit_depth_luma_minus8: u8,
    pub decoder_config: Arc<HevcDecoderConfig>,
}

#[derive(Debug, Clone, Copy)]
struct NclxColorInfo {
    matrix_coefficients: u16,
    full_range: bool,
}

#[derive(Debug, Clone)]
enum ColorInfoKind {
    // ICC profile bytes are detected but not decoded further: `DecodedFrame`
    // has no slot for an ICC profile and nothing downstream applies one, so
    // there is nothing to wire this payload into without a wider color-
    // management change (see the flag in the cleanup report for this).
    IccProfile,
    Nclx(NclxColorInfo),
}

#[derive(Debug, Clone)]
struct CleanAperture {
    width_n: u32,
    width_d: u32,
    height_n: u32,
    height_d: u32,
    horiz_off_n: i32,
    horiz_off_d: u32,
    vert_off_n: i32,
    vert_off_d: u32,
}

#[derive(Debug, Clone, Copy)]
struct ImageRotation {
    angle: u16, // degrees CW: 0, 90, 180, 270
}

#[derive(Debug, Clone, Copy)]
struct ImageMirror {
    axis: u8, // 0 = horizontal axis (T-B flip), 1 = vertical axis (L-R flip) per ISO/IEC 23008-12:2022
}

#[derive(Debug, Clone)]
enum Transform {
    CleanAperture(CleanAperture),
    Mirror(ImageMirror),
    Rotation(ImageRotation),
}

#[derive(Debug, Clone)]
enum ItemProperty {
    ImageExtents { width: u32, height: u32 },
    HevcConfig(HvcCConfig),
    ColorInfo(ColorInfoKind),
    CleanAperture(CleanAperture),
    Rotation(ImageRotation),
    Mirror(ImageMirror),
    AuxiliaryType(String),
    Unknown,
}

#[derive(Debug, Clone)]
struct PropertyAssoc {
    item_id: u32,
    properties: Vec<(u16, bool)>, // (1-based index, essential)
}

#[derive(Debug, Clone)]
struct ItemReference {
    reference_type: FourCC,
    from_item_id: u32,
    to_item_ids: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemKind {
    Hvc1,
    Grid,
    Iovl,
    Iden,
    Unknown,
}

impl From<FourCC> for ItemKind {
    fn from(f: FourCC) -> Self {
        match &f.0 {
            b"hvc1" => Self::Hvc1,
            b"grid" => Self::Grid,
            b"iovl" => Self::Iovl,
            b"iden" => Self::Iden,
            _ => Self::Unknown,
        }
    }
}

/// Resolved item with all associated properties applied.
#[derive(Debug)]
struct Item {
    id: u32,
    kind: ItemKind,
    dimensions: Option<(u32, u32)>,
    hevc_config: Option<HvcCConfig>,
    transforms: Vec<Transform>,
    nclx_color: Option<NclxColorInfo>,
    #[allow(dead_code)]
    has_icc_profile: bool,
    auxiliary_type: Option<String>,
}

// ---------------------------------------------------------------------------
// Parsed HEIF container
// ---------------------------------------------------------------------------

struct HeifContainer<'a> {
    data: &'a [u8],
    primary_item_id: u32,
    item_locations: Vec<ItemLocation>,
    item_infos: Vec<ItemInfo>,
    properties: Vec<ItemProperty>,
    property_assocs: Vec<PropertyAssoc>,
    item_references: Vec<ItemReference>,
    idat_data: Option<&'a [u8]>,
}

impl<'a> HeifContainer<'a> {
    fn primary_item(&self) -> Option<Item> {
        self.get_item(self.primary_item_id)
    }

    fn get_item(&self, item_id: u32) -> Option<Item> {
        let info = self.item_infos.iter().find(|i| i.item_id == item_id)?;

        let mut dimensions = None;
        let mut hevc_config = None;
        let mut transforms = Vec::new();
        let mut nclx_color = None;
        let mut has_icc_profile = false;
        let mut auxiliary_type = None;

        for assoc in self.property_assocs.iter().filter(|a| a.item_id == item_id) {
            for &(prop_idx, _essential) in &assoc.properties {
                if prop_idx == 0 {
                    continue;
                }
                let idx = prop_idx as usize - 1;
                if let Some(prop) = self.properties.get(idx) {
                    match prop {
                        ItemProperty::ImageExtents { width, height } => {
                            dimensions = Some((*width, *height));
                        }
                        ItemProperty::HevcConfig(cfg) => {
                            hevc_config = Some(cfg.clone());
                        }
                        ItemProperty::CleanAperture(clap) => {
                            transforms.push(Transform::CleanAperture(clap.clone()));
                        }
                        ItemProperty::Rotation(rot) => {
                            transforms.push(Transform::Rotation(*rot));
                        }
                        ItemProperty::Mirror(m) => {
                            transforms.push(Transform::Mirror(*m));
                        }
                        ItemProperty::ColorInfo(ColorInfoKind::Nclx(nclx)) => {
                            nclx_color = Some(*nclx);
                        }
                        ItemProperty::ColorInfo(ColorInfoKind::IccProfile) => {
                            has_icc_profile = true;
                        }
                        ItemProperty::AuxiliaryType(s) => {
                            auxiliary_type = Some(s.clone());
                        }
                        _ => {}
                    }
                }
            }
        }

        Some(Item {
            id: item_id,
            kind: ItemKind::from(info.item_type),
            dimensions,
            hevc_config,
            transforms,
            nclx_color,
            has_icc_profile,
            auxiliary_type,
        })
    }

    fn get_item_data(&self, item_id: u32) -> Option<Cow<'a, [u8]>> {
        let loc = self.item_locations.iter().find(|l| l.item_id == item_id)?;
        if loc.extents.is_empty() {
            return None;
        }
        let source = match loc.construction_method {
            0 => self.data,
            1 => self.idat_data?,
            _ => return None,
        };
        // Single extent zero-copy fast path
        if loc.extents.len() == 1 {
            let (off, len) = loc.extents[0];
            let start = usize::try_from(loc.base_offset.checked_add(off)?).ok()?;
            let length = usize::try_from(len).ok()?;
            let end = start.checked_add(length)?;
            if end <= source.len() {
                return Some(Cow::Borrowed(&source[start..end]));
            }
            return None;
        }
        // Multiple extents: validate and concatenate into an owned buffer.
        let max_combined = source.len().saturating_mul(2);
        let mut total_len = 0usize;
        for &(off, len) in &loc.extents {
            let start = usize::try_from(loc.base_offset.checked_add(off)?).ok()?;
            let length = usize::try_from(len).ok()?;
            let end = start.checked_add(length)?;
            if end > source.len() {
                return None;
            }
            total_len = total_len.checked_add(length)?;
            if total_len > max_combined {
                return None;
            }
        }
        let mut combined = Vec::with_capacity(total_len);
        for &(off, len) in &loc.extents {
            let start = (loc.base_offset + off) as usize;
            let length = len as usize;
            combined.extend_from_slice(&source[start..start + length]);
        }
        Some(Cow::Owned(combined))
    }

    fn find_auxiliary_items(&self, target_id: u32, aux_type_prefix: &str) -> Vec<u32> {
        self.item_references
            .iter()
            .filter(|r| r.reference_type == FourCC::AUXL && r.to_item_ids.contains(&target_id))
            .filter_map(|r| {
                let item = self.get_item(r.from_item_id)?;
                if let Some(ref at) = item.auxiliary_type {
                    if at.starts_with(aux_type_prefix) {
                        return Some(r.from_item_id);
                    }
                }
                None
            })
            .collect()
    }

    fn get_item_references(&self, from_id: u32, ref_type: FourCC) -> Vec<u32> {
        self.item_references
            .iter()
            .filter(|r| r.from_item_id == from_id && r.reference_type == ref_type)
            .flat_map(|r| r.to_item_ids.iter().copied())
            .collect()
    }

    fn find_thumbnails(&self, target_id: u32) -> Vec<u32> {
        self.item_references
            .iter()
            .filter(|r| r.reference_type == FourCC::THMB && r.to_item_ids.contains(&target_id))
            .map(|r| r.from_item_id)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Container parser
// ---------------------------------------------------------------------------

type R<T> = Result<T, DecodeError>;

fn container_err(msg: &'static str) -> DecodeError {
    DecodeError::Container(msg)
}

fn invalid_data(msg: &'static str) -> DecodeError {
    DecodeError::InvalidData(msg)
}

fn parse_container(data: &[u8]) -> R<HeifContainer<'_>> {
    let mut brand = FourCC(*b"    ");
    let mut compatible_brands: Vec<FourCC> = Vec::new();
    let mut primary_item_id = 0u32;
    let mut item_locations = Vec::new();
    let mut item_infos = Vec::new();
    let mut properties = Vec::new();
    let mut property_assocs = Vec::new();
    let mut item_references = Vec::new();
    let mut idat_data = None;

    for top in BoxIter::new(data) {
        match top.box_type {
            FourCC::FTYP => {
                parse_ftyp(top.content, &mut brand, &mut compatible_brands)?;
            }
            FourCC::META => {
                parse_meta(
                    top.content,
                    data,
                    &mut primary_item_id,
                    &mut item_locations,
                    &mut item_infos,
                    &mut properties,
                    &mut property_assocs,
                    &mut item_references,
                    &mut idat_data,
                )?;
            }
            _ => {}
        }
    }

    if brand.0 == *b"    " {
        return Err(container_err("missing ftyp box"));
    }

    Ok(HeifContainer {
        data,
        primary_item_id,
        item_locations,
        item_infos,
        properties,
        property_assocs,
        item_references,
        idat_data,
    })
}

fn parse_ftyp(content: &[u8], brand: &mut FourCC, compatible: &mut Vec<FourCC>) -> R<()> {
    if content.len() < 8 {
        return Err(container_err("ftyp too short"));
    }
    *brand = FourCC::from_bytes(&content[0..4]).unwrap();
    let mut offset = 8;
    while offset + 4 <= content.len() {
        if let Some(b) = FourCC::from_bytes(&content[offset..]) {
            compatible.push(b);
        }
        offset += 4;
    }

    let valid = [
        FourCC(*b"heic"),
        FourCC(*b"heix"),
        FourCC(*b"hevc"),
        FourCC(*b"hevx"),
        FourCC(*b"mif1"),
        FourCC(*b"msf1"),
    ];
    let is_heif = valid.contains(brand) || compatible.iter().any(|b| valid.contains(b));
    if !is_heif {
        return Err(container_err("not a HEIF file"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn parse_meta<'a>(
    content: &'a [u8],
    file_data: &'a [u8],
    primary_item_id: &mut u32,
    item_locations: &mut Vec<ItemLocation>,
    item_infos: &mut Vec<ItemInfo>,
    properties: &mut Vec<ItemProperty>,
    property_assocs: &mut Vec<PropertyAssoc>,
    item_references: &mut Vec<ItemReference>,
    idat_data: &mut Option<&'a [u8]>,
) -> R<()> {
    if content.len() < 4 {
        return Err(container_err("meta box too short"));
    }
    let inner = &content[4..];

    for child in BoxIter::new(inner) {
        match child.box_type {
            FourCC::PITM => {
                *primary_item_id = parse_pitm(child.content)?;
            }
            FourCC::ILOC => {
                parse_iloc(child.content, item_locations)?;
            }
            FourCC::IINF => {
                parse_iinf(child.content, item_infos)?;
            }
            FourCC::IPRP => {
                parse_iprp(child.content, properties, property_assocs)?;
            }
            FourCC::IREF => {
                parse_iref(child.content, item_references)?;
            }
            _ => {
                // idat inside meta
                if child.box_type == FourCC::IDAT {
                    *idat_data = Some(child.content);
                }
                let _ = file_data; // suppress unused warning
            }
        }
    }
    Ok(())
}

fn parse_pitm(content: &[u8]) -> R<u32> {
    if content.len() < 4 {
        return Err(container_err("pitm too short"));
    }
    let version = content[0];
    if version == 0 {
        if content.len() < 6 {
            return Err(container_err("pitm v0 too short"));
        }
        Ok(u16::from_be_bytes([content[4], content[5]]) as u32)
    } else {
        if content.len() < 8 {
            return Err(container_err("pitm v1 too short"));
        }
        Ok(u32::from_be_bytes([
            content[4], content[5], content[6], content[7],
        ]))
    }
}

fn parse_iloc(content: &[u8], locs: &mut Vec<ItemLocation>) -> R<()> {
    if content.len() < 8 {
        return Err(container_err("iloc too short"));
    }
    let version = content[0];
    let offset_size = (content[4] >> 4) & 0xF;
    let length_size = content[4] & 0xF;
    let base_offset_size = (content[5] >> 4) & 0xF;
    let index_size = if version >= 1 { content[5] & 0xF } else { 0 };

    let mut pos = 6;
    let item_count = if version < 2 {
        let c = u16::from_be_bytes([content[pos], content[pos + 1]]) as u32;
        pos += 2;
        c
    } else {
        if content.len() < 10 {
            return Err(container_err("iloc v2 too short"));
        }
        let c = u32::from_be_bytes([
            content[pos],
            content[pos + 1],
            content[pos + 2],
            content[pos + 3],
        ]);
        pos += 4;
        c
    };

    let min_item_bytes = (if version < 2 { 2usize } else { 4 })
        + (if version >= 1 { 2 } else { 0 })
        + 2
        + base_offset_size as usize
        + 2;
    let max_possible_items = content.len().saturating_sub(pos) / min_item_bytes.max(1);
    let capped_items = (item_count as usize).min(max_possible_items);
    let extent_entry_size = (if version >= 1 { index_size as usize } else { 0 })
        + offset_size as usize
        + length_size as usize;

    for _ in 0..capped_items {
        let id_size = if version < 2 { 2usize } else { 4 };
        if pos + id_size > content.len() {
            break;
        }
        let item_id = if version < 2 {
            let id = u16::from_be_bytes([content[pos], content[pos + 1]]) as u32;
            pos += 2;
            id
        } else {
            let id = u32::from_be_bytes([
                content[pos],
                content[pos + 1],
                content[pos + 2],
                content[pos + 3],
            ]);
            pos += 4;
            id
        };

        let construction_method = if version >= 1 {
            if pos + 2 > content.len() {
                break;
            }
            let m = content[pos + 1] & 0xF;
            pos += 2;
            m
        } else {
            0
        };

        if pos + 2 > content.len() {
            break;
        }
        pos += 2; // data_reference_index

        let base_offset = read_uint(content, &mut pos, base_offset_size as usize);

        if pos + 2 > content.len() {
            break;
        }
        let extent_count = u16::from_be_bytes([content[pos], content[pos + 1]]) as usize;
        pos += 2;

        if extent_entry_size == 0 && extent_count > 1 {
            return Err(container_err("iloc repeated zero-sized extents"));
        }
        if extent_entry_size > 0 {
            let needed = extent_count
                .checked_mul(extent_entry_size)
                .ok_or_else(|| container_err("iloc extent count overflow"))?;
            if pos + needed > content.len() {
                return Err(container_err("iloc extents truncated"));
            }
        }

        let mut extents = Vec::with_capacity(extent_count);
        for _ in 0..extent_count {
            if version >= 1 && index_size > 0 {
                pos += index_size as usize;
            }
            let ext_off = read_uint(content, &mut pos, offset_size as usize);
            let ext_len = read_uint(content, &mut pos, length_size as usize);
            extents.push((ext_off, ext_len));
        }
        locs.push(ItemLocation {
            item_id,
            construction_method,
            base_offset,
            extents,
        });
    }
    Ok(())
}

fn read_uint(data: &[u8], pos: &mut usize, size: usize) -> u64 {
    if size == 0 || *pos + size > data.len() {
        return 0;
    }
    let mut v = 0u64;
    for i in 0..size {
        v = (v << 8) | data[*pos + i] as u64;
    }
    *pos += size;
    v
}

fn parse_iinf(content: &[u8], infos: &mut Vec<ItemInfo>) -> R<()> {
    if content.len() < 6 {
        return Err(container_err("iinf too short"));
    }
    let version = content[0];
    let mut pos = 4;
    let entry_count = if version == 0 {
        let c = u16::from_be_bytes([content[pos], content[pos + 1]]) as u32;
        pos += 2;
        c
    } else {
        let c = u32::from_be_bytes([
            content[pos],
            content[pos + 1],
            content[pos + 2],
            content[pos + 3],
        ]);
        pos += 4;
        c
    };
    let remaining = &content[pos..];
    let mut count = 0;
    for child in BoxIter::new(remaining) {
        if child.box_type == FourCC::INFE {
            if let Ok(info) = parse_infe(child.content) {
                infos.push(info);
                count += 1;
                if count >= entry_count {
                    break;
                }
            }
        }
    }
    Ok(())
}

fn parse_infe(content: &[u8]) -> Result<ItemInfo, ()> {
    let version = *content.first().ok_or(())?;
    let min_len = match version {
        0..=1 => 8,
        2 => 12,
        _ => 14,
    };
    if content.len() < min_len {
        return Err(());
    }
    let mut pos = 4;

    let item_id = if version < 3 {
        let id = u16::from_be_bytes([content[pos], content[pos + 1]]) as u32;
        pos += 2;
        id
    } else {
        let id = u32::from_be_bytes([
            content[pos],
            content[pos + 1],
            content[pos + 2],
            content[pos + 3],
        ]);
        pos += 4;
        id
    };
    pos += 2; // protection index

    let item_type = if version >= 2 {
        let ft = FourCC::from_bytes(&content[pos..]).ok_or(())?;
        pos += 4;
        ft
    } else {
        FourCC(*b"    ")
    };

    if pos < content.len() {
        // item_name (null-terminated) is not consumed downstream; skip past it
        // to reach content_type without materializing the string.
        let end = content[pos..].iter().position(|&b| b == 0).unwrap_or(0);
        pos += end + 1;
    }

    let content_type = if pos < content.len() {
        let end = content[pos..].iter().position(|&b| b == 0).unwrap_or(0);
        str::from_utf8(&content[pos..pos + end])
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    };

    Ok(ItemInfo {
        item_id,
        item_type,
        content_type,
    })
}

fn parse_iprp(
    content: &[u8],
    props: &mut Vec<ItemProperty>,
    assocs: &mut Vec<PropertyAssoc>,
) -> R<()> {
    for child in BoxIter::new(content) {
        match child.box_type {
            FourCC::IPCO => parse_ipco(child.content, props)?,
            FourCC::IPMA => parse_ipma(child.content, assocs)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_ipco(content: &[u8], props: &mut Vec<ItemProperty>) -> R<()> {
    for child in BoxIter::new(content) {
        let prop = match child.box_type {
            FourCC::ISPE => parse_ispe(child.content)
                .map(|(w, h)| ItemProperty::ImageExtents {
                    width: w,
                    height: h,
                })
                .unwrap_or(ItemProperty::Unknown),
            FourCC::HVCC | FourCC::HVCB => parse_hvcc(child.content)
                .map(ItemProperty::HevcConfig)
                .unwrap_or(ItemProperty::Unknown),
            FourCC::COLR => parse_colr(child.content)
                .map(ItemProperty::ColorInfo)
                .unwrap_or(ItemProperty::Unknown),
            FourCC::CLAP => parse_clap(child.content)
                .map(ItemProperty::CleanAperture)
                .unwrap_or(ItemProperty::Unknown),
            FourCC::IROT => parse_irot(child.content)
                .map(ItemProperty::Rotation)
                .unwrap_or(ItemProperty::Unknown),
            FourCC::IMIR => parse_imir(child.content)
                .map(ItemProperty::Mirror)
                .unwrap_or(ItemProperty::Unknown),
            FourCC::AUXC => parse_auxc(child.content)
                .map(ItemProperty::AuxiliaryType)
                .unwrap_or(ItemProperty::Unknown),
            _ => ItemProperty::Unknown,
        };
        props.push(prop);
    }
    Ok(())
}

fn parse_ispe(c: &[u8]) -> Option<(u32, u32)> {
    if c.len() < 12 {
        return None;
    }
    let w = u32::from_be_bytes([c[4], c[5], c[6], c[7]]);
    let h = u32::from_be_bytes([c[8], c[9], c[10], c[11]]);
    Some((w, h))
}

fn parse_hvcc(c: &[u8]) -> Option<HvcCConfig> {
    if c.len() < 23 {
        return None;
    }
    let chroma_format = c[16] & 0x3;
    let bit_depth_luma_minus8 = c[17] & 0x7;
    let length_size_minus_one = c[21] & 0x3;
    let num_arrays = c[22];
    let mut pos = 23;
    let mut nal_units = Vec::new();
    for _ in 0..num_arrays {
        if pos + 3 > c.len() {
            break;
        }
        pos += 1; // nal_unit_type / array_completeness
        let num_nalus = u16::from_be_bytes([c[pos], c[pos + 1]]);
        pos += 2;
        for _ in 0..num_nalus {
            if pos + 2 > c.len() {
                break;
            }
            let nalu_len = u16::from_be_bytes([c[pos], c[pos + 1]]) as usize;
            pos += 2;
            if pos + nalu_len > c.len() {
                break;
            }
            nal_units.push(c[pos..pos + nalu_len].to_vec());
            pos += nalu_len;
        }
    }
    Some(HvcCConfig {
        chroma_format,
        bit_depth_luma_minus8,
        decoder_config: Arc::new(HevcDecoderConfig {
            length_size_minus_one,
            nal_units,
        }),
    })
}

fn parse_colr(c: &[u8]) -> Option<ColorInfoKind> {
    if c.len() < 4 {
        return None;
    }
    match &c[0..4] {
        b"nclx" => {
            if c.len() < 11 {
                return None;
            }
            Some(ColorInfoKind::Nclx(NclxColorInfo {
                matrix_coefficients: u16::from_be_bytes([c[8], c[9]]),
                full_range: (c[10] >> 7) != 0,
            }))
        }
        b"prof" | b"ricc" => Some(ColorInfoKind::IccProfile),
        _ => None,
    }
}

fn parse_clap(c: &[u8]) -> Option<CleanAperture> {
    if c.len() < 32 {
        return None;
    }
    Some(CleanAperture {
        width_n: u32::from_be_bytes([c[0], c[1], c[2], c[3]]),
        width_d: u32::from_be_bytes([c[4], c[5], c[6], c[7]]),
        height_n: u32::from_be_bytes([c[8], c[9], c[10], c[11]]),
        height_d: u32::from_be_bytes([c[12], c[13], c[14], c[15]]),
        horiz_off_n: i32::from_be_bytes([c[16], c[17], c[18], c[19]]),
        horiz_off_d: u32::from_be_bytes([c[20], c[21], c[22], c[23]]),
        vert_off_n: i32::from_be_bytes([c[24], c[25], c[26], c[27]]),
        vert_off_d: u32::from_be_bytes([c[28], c[29], c[30], c[31]]),
    })
}

fn parse_irot(c: &[u8]) -> Option<ImageRotation> {
    let angle = match c.first()? & 0x03 {
        0 => 0,
        1 => 270,
        2 => 180,
        3 => 90,
        _ => 0,
    };
    Some(ImageRotation { angle })
}

fn parse_imir(c: &[u8]) -> Option<ImageMirror> {
    Some(ImageMirror {
        axis: c.first()? & 0x01,
    })
}

fn parse_auxc(c: &[u8]) -> Option<String> {
    if c.len() < 5 {
        return None;
    }
    let data = &c[4..];
    let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
    Some(str::from_utf8(&data[..end]).unwrap_or("").to_string())
}

fn parse_ipma(content: &[u8], assocs: &mut Vec<PropertyAssoc>) -> R<()> {
    if content.len() < 8 {
        return Err(container_err("ipma too short"));
    }
    let version = content[0];
    let flags = u32::from_be_bytes([0, content[1], content[2], content[3]]);
    let mut pos = 4;
    let entry_count = u32::from_be_bytes([
        content[pos],
        content[pos + 1],
        content[pos + 2],
        content[pos + 3],
    ]);
    pos += 4;

    for _ in 0..entry_count {
        let id_size = if version < 1 { 2 } else { 4 };
        if pos + id_size > content.len() {
            break;
        }
        let item_id = if version < 1 {
            let id = u16::from_be_bytes([content[pos], content[pos + 1]]) as u32;
            pos += 2;
            id
        } else {
            let id = u32::from_be_bytes([
                content[pos],
                content[pos + 1],
                content[pos + 2],
                content[pos + 3],
            ]);
            pos += 4;
            id
        };
        if pos >= content.len() {
            break;
        }
        let assoc_count = content[pos];
        pos += 1;
        let mut properties = Vec::with_capacity(assoc_count as usize);
        for _ in 0..assoc_count {
            if pos >= content.len() {
                break;
            }
            let (essential, prop_idx) = if (flags & 1) != 0 {
                if pos + 2 > content.len() {
                    break;
                }
                let v = u16::from_be_bytes([content[pos], content[pos + 1]]);
                pos += 2;
                ((v >> 15) != 0, v & 0x7FFF)
            } else {
                let v = content[pos];
                pos += 1;
                ((v >> 7) != 0, (v & 0x7F) as u16)
            };
            properties.push((prop_idx, essential));
        }
        assocs.push(PropertyAssoc {
            item_id,
            properties,
        });
    }
    Ok(())
}

fn parse_iref(content: &[u8], refs: &mut Vec<ItemReference>) -> R<()> {
    if content.len() < 4 {
        return Err(container_err("iref too short"));
    }
    let version = content[0];
    let remaining = &content[4..];
    for child in BoxIter::new(remaining) {
        let ref_type = child.box_type;
        let data = child.content;
        let mut pos = 0;
        while pos < data.len() {
            let id_size = if version == 0 { 2usize } else { 4 };
            if pos + id_size > data.len() {
                break;
            }
            let from_id = if version == 0 {
                let id = u16::from_be_bytes([data[pos], data[pos + 1]]) as u32;
                pos += 2;
                id
            } else {
                let id =
                    u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
                pos += 4;
                id
            };
            if pos + 2 > data.len() {
                break;
            }
            let ref_count = u16::from_be_bytes([data[pos], data[pos + 1]]);
            pos += 2;
            let mut to_ids = Vec::with_capacity(ref_count as usize);
            for _ in 0..ref_count {
                if pos + id_size > data.len() {
                    break;
                }
                let to_id = if version == 0 {
                    let id = u16::from_be_bytes([data[pos], data[pos + 1]]) as u32;
                    pos += 2;
                    id
                } else {
                    let id = u32::from_be_bytes([
                        data[pos],
                        data[pos + 1],
                        data[pos + 2],
                        data[pos + 3],
                    ]);
                    pos += 4;
                    id
                };
                to_ids.push(to_id);
            }
            refs.push(ItemReference {
                reference_type: ref_type,
                from_item_id: from_id,
                to_item_ids: to_ids,
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// HEVC helpers
// ---------------------------------------------------------------------------

fn hevc_decode_item_data(item: &Item, data: &[u8]) -> R<DecodedFrame> {
    if let Some(ref cfg) = item.hevc_config {
        hevc::decode_with_config(&cfg.decoder_config, data).map_err(DecodeError::HevcDecode)
    } else {
        hevc::decode(data).map_err(DecodeError::HevcDecode)
    }
}

fn parse_raw_hevc_sps_info(data: &[u8]) -> Result<(u32, u32, u8, u8), HevcError> {
    let nal_units = hevc::bitstream::parse_nal_units(data)?;
    for nal in &nal_units {
        if nal.nal_type == hevc::bitstream::NalType::SpsNut {
            let sps = hevc::params::parse_sps(&nal.payload)?;
            let (width, height) = if sps.conformance_window_flag {
                let (sub_w, sub_h) = match sps.chroma_format_idc {
                    0 => (1u32, 1u32),
                    1 => (2, 2),
                    2 => (2, 1),
                    3 => (1, 1),
                    _ => (2, 2),
                };
                let cl = sps.conf_win_offset.0.saturating_mul(sub_w);
                let cr = sps.conf_win_offset.1.saturating_mul(sub_w);
                let ct = sps.conf_win_offset.2.saturating_mul(sub_h);
                let cb = sps.conf_win_offset.3.saturating_mul(sub_h);
                let w = sps
                    .pic_width_in_luma_samples
                    .saturating_sub(cl)
                    .saturating_sub(cr)
                    .max(1);
                let h = sps
                    .pic_height_in_luma_samples
                    .saturating_sub(ct)
                    .saturating_sub(cb)
                    .max(1);
                (w, h)
            } else {
                (
                    sps.pic_width_in_luma_samples,
                    sps.pic_height_in_luma_samples,
                )
            };
            return Ok((width, height, sps.bit_depth_y(), sps.chroma_format_idc));
        }
    }
    Err(HevcError::MissingParameterSet("SPS"))
}

fn validate_canvas_dims(width: u32, height: u32, chroma_format: u8, limits: &Limits) -> R<()> {
    if width == 0 || height == 0 {
        return Err(invalid_data("zero image dimensions"));
    }
    limits.check_dimensions(width, height)?;
    width
        .checked_mul(height)
        .ok_or(DecodeError::LimitExceeded("dimensions overflow u32"))?;

    let luma_samples = u64::from(width) * u64::from(height);
    let chroma_samples = match chroma_format {
        0 => 0,
        1 => u64::from(width.div_ceil(2)) * u64::from(height.div_ceil(2)) * 2,
        2 => u64::from(width.div_ceil(2)) * u64::from(height) * 2,
        3 => luma_samples.saturating_mul(2),
        _ => u64::from(width.div_ceil(2)) * u64::from(height.div_ceil(2)) * 2,
    };
    let plane_bytes = luma_samples
        .saturating_add(chroma_samples)
        .saturating_mul(2);
    let block_bytes = u64::from(width.div_ceil(4))
        .saturating_mul(u64::from(height.div_ceil(4)))
        .saturating_mul(2);
    limits.check_memory(plane_bytes.saturating_add(block_bytes))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Decode pipeline
// ---------------------------------------------------------------------------

fn apply_color_info(frame: &mut DecodedFrame, nclx: Option<NclxColorInfo>) {
    if let Some(nclx) = nclx {
        frame.full_range = nclx.full_range;
        frame.matrix_coeffs = nclx.matrix_coefficients as u8;
    }
}

fn apply_transforms(frame: DecodedFrame, transforms: &[Transform]) -> DecodedFrame {
    let mut f = frame;
    for t in transforms {
        match t {
            Transform::CleanAperture(clap) => f = apply_clean_aperture(f, clap),
            // ISO/IEC 23008-12:2022 §6.5.12:
            //   axis == 0: horizontal axis (top-to-bottom flip)
            //   axis == 1: vertical axis (left-to-right flip)
            Transform::Mirror(m) => match m.axis {
                0 => f.mirror_vertical_in_place(),
                1 => f.mirror_horizontal_in_place(),
                _ => {}
            },
            Transform::Rotation(r) => match r.angle {
                90 => f = f.rotate_90_cw(),
                180 => f.rotate_180_in_place(),
                270 => f = f.rotate_270_cw(),
                _ => {}
            },
        }
    }
    f
}

fn decode_item_raw(
    container: &HeifContainer<'_>,
    item: &Item,
    depth: u32,
    limits: &Limits,
) -> R<DecodedFrame> {
    if depth > 8 {
        return Err(invalid_data("derived image reference chain too deep"));
    }
    let mut frame = match item.kind {
        ItemKind::Grid => decode_grid(container, item, limits)?,
        ItemKind::Iden => decode_iden(container, item, depth, limits)?,
        ItemKind::Iovl => decode_iovl(container, item, depth, limits)?,
        _ => {
            let data = container
                .get_item_data(item.id)
                .ok_or_else(|| invalid_data("missing image data"))?;
            hevc_decode_item_data(item, &data)?
        }
    };
    apply_color_info(&mut frame, item.nclx_color);
    Ok(frame)
}

fn decode_item(
    container: &HeifContainer<'_>,
    item: &Item,
    depth: u32,
    limits: &Limits,
) -> R<DecodedFrame> {
    let frame = decode_item_raw(container, item, depth, limits)?;
    Ok(apply_transforms(frame, &item.transforms))
}

fn decode_iden(
    container: &HeifContainer<'_>,
    item: &Item,
    depth: u32,
    limits: &Limits,
) -> R<DecodedFrame> {
    let source_ids = container.get_item_references(item.id, FourCC::DIMG);
    let &source_id = source_ids
        .first()
        .ok_or_else(|| invalid_data("iden has no dimg reference"))?;
    let source = container
        .get_item(source_id)
        .ok_or_else(|| invalid_data("iden dimg target not found"))?;
    decode_item(container, &source, depth + 1, limits)
}

struct GridTileTask<'a> {
    decoder_config: Arc<HevcDecoderConfig>,
    data: Cow<'a, [u8]>,
}

fn blit_grid_tile(
    output: &mut DecodedFrame,
    tile_frame: &DecodedFrame,
    tile_idx: usize,
    cols: u32,
    tile_width: u32,
    tile_height: u32,
) {
    if tile_idx == 0 {
        output.full_range = tile_frame.full_range;
        output.matrix_coeffs = tile_frame.matrix_coeffs;
    }
    let tile_row = tile_idx as u32 / cols;
    let tile_col = tile_idx as u32 % cols;
    let Some(dst_x) = tile_col.checked_mul(tile_width) else {
        return;
    };
    let Some(dst_y) = tile_row.checked_mul(tile_height) else {
        return;
    };
    if dst_x >= output.width || dst_y >= output.height {
        return;
    }

    let copy_w = tile_frame
        .cropped_width()
        .min(tile_width)
        .min(output.width - dst_x) as usize;
    let copy_h = tile_frame
        .cropped_height()
        .min(tile_height)
        .min(output.height - dst_y) as usize;
    if copy_w == 0 || copy_h == 0 {
        return;
    }
    let src_x_start = tile_frame.crop_left as usize;
    let src_y_start = tile_frame.crop_top as usize;
    let src_ys = tile_frame.y_stride();
    let dst_ys = output.y_stride();
    let dst_x_us = dst_x as usize;
    let dst_y_us = dst_y as usize;

    // Luma
    for row in 0..copy_h {
        let src_off = (src_y_start + row) * src_ys + src_x_start;
        let dst_off = (dst_y_us + row) * dst_ys + dst_x_us;
        if src_off + copy_w <= tile_frame.y_plane.len() && dst_off + copy_w <= output.y_plane.len()
        {
            output.y_plane[dst_off..dst_off + copy_w]
                .copy_from_slice(&tile_frame.y_plane[src_off..src_off + copy_w]);
        }
    }

    // Chroma
    if output.chroma_format > 0 && tile_frame.chroma_format == output.chroma_format {
        let (sub_x, sub_y) = output.chroma_subsampling();
        let c_copy_w = (copy_w as u32).div_ceil(sub_x) as usize;
        let c_copy_h = (copy_h as u32).div_ceil(sub_y) as usize;
        let c_dst_x = (dst_x / sub_x) as usize;
        let c_dst_y = (dst_y / sub_y) as usize;
        let c_src_x = (tile_frame.crop_left / sub_x) as usize;
        let c_src_y = (tile_frame.crop_top / sub_y) as usize;
        let src_cs = tile_frame.c_stride();
        let dst_cs = output.c_stride();
        let max_cw = c_copy_w
            .min(src_cs.saturating_sub(c_src_x))
            .min(dst_cs.saturating_sub(c_dst_x));
        if max_cw > 0 {
            for row in 0..c_copy_h {
                let src_off = (c_src_y + row) * src_cs + c_src_x;
                let dst_off = (c_dst_y + row) * dst_cs + c_dst_x;
                if src_off + max_cw <= tile_frame.cb_plane.len()
                    && dst_off + max_cw <= output.cb_plane.len()
                {
                    output.cb_plane[dst_off..dst_off + max_cw]
                        .copy_from_slice(&tile_frame.cb_plane[src_off..src_off + max_cw]);
                    output.cr_plane[dst_off..dst_off + max_cw]
                        .copy_from_slice(&tile_frame.cr_plane[src_off..src_off + max_cw]);
                }
            }
        }
    }
}

fn decode_grid(
    container: &HeifContainer<'_>,
    grid_item: &Item,
    limits: &Limits,
) -> R<DecodedFrame> {
    let grid_data = container
        .get_item_data(grid_item.id)
        .ok_or_else(|| invalid_data("missing grid descriptor"))?;
    if grid_data.len() < 8 {
        return Err(invalid_data("grid descriptor too short"));
    }
    let flags = grid_data[1];
    let rows = grid_data[2] as u32 + 1;
    let cols = grid_data[3] as u32 + 1;
    let (output_width, output_height) = if (flags & 1) != 0 {
        if grid_data.len() < 12 {
            return Err(invalid_data("grid descriptor too short for 32-bit dims"));
        }
        (
            u32::from_be_bytes([grid_data[4], grid_data[5], grid_data[6], grid_data[7]]),
            u32::from_be_bytes([grid_data[8], grid_data[9], grid_data[10], grid_data[11]]),
        )
    } else {
        (
            u16::from_be_bytes([grid_data[4], grid_data[5]]) as u32,
            u16::from_be_bytes([grid_data[6], grid_data[7]]) as u32,
        )
    };

    let tile_ids = container.get_item_references(grid_item.id, FourCC::DIMG);
    let expected = (rows * cols) as usize;
    if tile_ids.len() != expected {
        return Err(invalid_data("grid tile count mismatch"));
    }

    let first_tile = container
        .get_item(tile_ids[0])
        .ok_or_else(|| invalid_data("missing tile item"))?;
    let first_tile_cfg = first_tile
        .hevc_config
        .as_ref()
        .ok_or_else(|| invalid_data("missing tile hvcC config"))?;
    let (tile_width, tile_height) = first_tile
        .dimensions
        .or_else(|| {
            hevc::get_info_from_config(&first_tile_cfg.decoder_config)
                .ok()
                .map(|info| (info.width, info.height))
        })
        .ok_or_else(|| invalid_data("missing tile dimensions"))?;
    if tile_width == 0 || tile_height == 0 {
        return Err(invalid_data("zero tile dimensions"));
    }

    let bit_depth = first_tile_cfg.bit_depth_luma_minus8 + 8;
    let chroma_format = first_tile_cfg.chroma_format;
    validate_canvas_dims(output_width, output_height, chroma_format, limits)?;

    // Deduplicate unique tile payloads so repeated `dimg` item IDs never
    // amplify owned multi-extent buffers, and cap cumulative owned payload
    // memory against the container source length.
    let mut unique_by_id: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut unique_tiles: Vec<GridTileTask<'_>> = Vec::new();
    let mut task_indices: Vec<usize> = Vec::with_capacity(tile_ids.len());
    let max_owned_bytes = container.data.len().saturating_mul(2);
    let mut owned_bytes = 0usize;
    for &tid in &tile_ids {
        if let Some(&u_idx) = unique_by_id.get(&tid) {
            task_indices.push(u_idx);
            continue;
        }
        let tile_item = container
            .get_item(tid)
            .ok_or_else(|| invalid_data("missing tile item"))?;
        let tile_cfg = tile_item.hevc_config.as_ref().unwrap_or(first_tile_cfg);
        if tile_cfg.bit_depth_luma_minus8 + 8 != bit_depth
            || tile_cfg.chroma_format != chroma_format
        {
            return Err(invalid_data("grid tile format mismatch"));
        }
        let data = container
            .get_item_data(tid)
            .ok_or_else(|| invalid_data("missing tile data"))?;
        if let Cow::Owned(ref buf) = data {
            owned_bytes = owned_bytes
                .checked_add(buf.len())
                .ok_or(DecodeError::LimitExceeded("grid tile payload overflow"))?;
            if owned_bytes > max_owned_bytes {
                return Err(DecodeError::LimitExceeded("grid tile payload too large"));
            }
        }
        let u_idx = unique_tiles.len();
        unique_tiles.push(GridTileTask {
            decoder_config: Arc::clone(&tile_cfg.decoder_config),
            data,
        });
        unique_by_id.insert(tid, u_idx);
        task_indices.push(u_idx);
    }

    let mut output =
        DecodedFrame::with_params_filled(output_width, output_height, bit_depth, chroma_format, 0);

    let tile_count = task_indices.len();
    let num_workers = if tile_count <= 1 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(tile_count)
    };

    if num_workers <= 1 {
        for (tile_idx, &u_idx) in task_indices.iter().enumerate() {
            let task = &unique_tiles[u_idx];
            let tile_frame = hevc::decode_with_config(&task.decoder_config, &task.data)
                .map_err(DecodeError::HevcDecode)?;
            blit_grid_tile(
                &mut output,
                &tile_frame,
                tile_idx,
                cols,
                tile_width,
                tile_height,
            );
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let output_mutex = Mutex::new(&mut output);
        let first_err: Mutex<Option<DecodeError>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..num_workers {
                scope.spawn(|| {
                    while !failed.load(Ordering::Relaxed) {
                        let tile_idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if tile_idx >= tile_count {
                            break;
                        }
                        let task = &unique_tiles[task_indices[tile_idx]];
                        let tile_frame =
                            match hevc::decode_with_config(&task.decoder_config, &task.data) {
                                Ok(f) => f,
                                Err(e) => {
                                    failed.store(true, Ordering::Relaxed);
                                    let mut guard =
                                        first_err.lock().unwrap_or_else(|p| p.into_inner());
                                    if guard.is_none() {
                                        *guard = Some(DecodeError::HevcDecode(e));
                                    }
                                    break;
                                }
                            };
                        let mut out = output_mutex.lock().unwrap_or_else(|p| p.into_inner());
                        blit_grid_tile(
                            &mut out,
                            &tile_frame,
                            tile_idx,
                            cols,
                            tile_width,
                            tile_height,
                        );
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            return Err(err);
        }
    }

    Ok(output)
}

fn decode_iovl(
    container: &HeifContainer<'_>,
    iovl_item: &Item,
    depth: u32,
    limits: &Limits,
) -> R<DecodedFrame> {
    let iovl_data = container
        .get_item_data(iovl_item.id)
        .ok_or_else(|| invalid_data("missing overlay descriptor"))?;
    if iovl_data.len() < 6 {
        return Err(invalid_data("overlay descriptor too short"));
    }
    let flags = iovl_data[1];
    let large = (flags & 1) != 0;

    let tile_ids = container.get_item_references(iovl_item.id, FourCC::DIMG);
    if tile_ids.is_empty() {
        return Err(invalid_data("overlay has no tile references"));
    }

    // ISO/IEC 23008-12 §6.6.2.4.2 `ImageOverlay`:
    //   uint(8) version = 0;
    //   uint(8) flags;
    //   uint(16) canvas_fill_value[4];
    //   uint(FieldLength) output_width, output_height;
    //   for each dimg: int(FieldLength) horizontal_offset, vertical_offset;
    let off_size = if large { 4usize } else { 2 };
    let per_tile = 2 * off_size;
    let header_and_fill: usize = 2 + 8; // version(1) + flags(1) + 4 * u16 fill
    let tile_data_size = tile_ids
        .len()
        .checked_mul(per_tile)
        .ok_or_else(|| invalid_data("overlay descriptor size overflow"))?;
    let required_size = header_and_fill
        .checked_add(2 * off_size)
        .and_then(|n| n.checked_add(tile_data_size))
        .ok_or_else(|| invalid_data("overlay descriptor size overflow"))?;
    if iovl_data.len() < required_size {
        return Err(invalid_data("overlay descriptor too short for tiles"));
    }

    let num_fill_channels = 4usize;
    let mut fill_values = [0u16; 4];
    for i in 0..4 {
        fill_values[i] = u16::from_be_bytes([iovl_data[2 + i * 2], iovl_data[2 + i * 2 + 1]]);
    }
    let mut pos = header_and_fill;

    let (canvas_width, canvas_height) = if large {
        if pos + 8 > iovl_data.len() {
            return Err(invalid_data("overlay descriptor truncated"));
        }
        let w = u32::from_be_bytes([
            iovl_data[pos],
            iovl_data[pos + 1],
            iovl_data[pos + 2],
            iovl_data[pos + 3],
        ]);
        let h = u32::from_be_bytes([
            iovl_data[pos + 4],
            iovl_data[pos + 5],
            iovl_data[pos + 6],
            iovl_data[pos + 7],
        ]);
        pos += 8;
        (w, h)
    } else {
        if pos + 4 > iovl_data.len() {
            return Err(invalid_data("overlay descriptor truncated"));
        }
        let w = u16::from_be_bytes([iovl_data[pos], iovl_data[pos + 1]]) as u32;
        let h = u16::from_be_bytes([iovl_data[pos + 2], iovl_data[pos + 3]]) as u32;
        pos += 4;
        (w, h)
    };

    let mut offsets = Vec::with_capacity(tile_ids.len());
    for _ in 0..tile_ids.len() {
        let (x, y) = if large {
            if pos + 8 > iovl_data.len() {
                return Err(invalid_data("overlay offset data truncated"));
            }
            let x = i32::from_be_bytes([
                iovl_data[pos],
                iovl_data[pos + 1],
                iovl_data[pos + 2],
                iovl_data[pos + 3],
            ]);
            let y = i32::from_be_bytes([
                iovl_data[pos + 4],
                iovl_data[pos + 5],
                iovl_data[pos + 6],
                iovl_data[pos + 7],
            ]);
            pos += 8;
            (x, y)
        } else {
            if pos + 4 > iovl_data.len() {
                return Err(invalid_data("overlay offset data truncated"));
            }
            let x = i16::from_be_bytes([iovl_data[pos], iovl_data[pos + 1]]) as i32;
            let y = i16::from_be_bytes([iovl_data[pos + 2], iovl_data[pos + 3]]) as i32;
            pos += 4;
            (x, y)
        };
        offsets.push((x, y));
    }

    let first_tile_item = container
        .get_item(tile_ids[0])
        .ok_or_else(|| invalid_data("missing overlay tile item"))?;
    let first_tile_cfg = first_tile_item
        .hevc_config
        .as_ref()
        .ok_or_else(|| invalid_data("missing overlay tile hvcC"))?;
    let bit_depth = first_tile_cfg.bit_depth_luma_minus8 + 8;
    let chroma_format = first_tile_cfg.chroma_format;
    validate_canvas_dims(canvas_width, canvas_height, chroma_format, limits)?;

    let mut output =
        DecodedFrame::with_params_filled(canvas_width, canvas_height, bit_depth, chroma_format, 0);
    let fill_shift = 16u32.saturating_sub(bit_depth as u32);
    let y_fill = fill_values[0] >> fill_shift;
    let cb_fill = if num_fill_channels > 1 {
        fill_values[1] >> fill_shift
    } else {
        1u16 << (bit_depth - 1)
    };
    let cr_fill = if num_fill_channels > 2 {
        fill_values[2] >> fill_shift
    } else {
        1u16 << (bit_depth - 1)
    };
    output.y_plane.fill(y_fill);
    output.cb_plane.fill(cb_fill);
    output.cr_plane.fill(cr_fill);

    for (idx, &tile_id) in tile_ids.iter().enumerate() {
        let tile_item = container
            .get_item(tile_id)
            .ok_or_else(|| invalid_data("missing overlay tile"))?;
        let tile_frame = decode_item(container, &tile_item, depth + 1, limits)?;
        if idx == 0 {
            output.full_range = tile_frame.full_range;
            output.matrix_coeffs = tile_frame.matrix_coeffs;
        }
        let tile_w = tile_frame.cropped_width();
        let tile_h = tile_frame.cropped_height();
        let off_x = i64::from(offsets[idx].0);
        let off_y = i64::from(offsets[idx].1);
        if off_x >= i64::from(canvas_width)
            || off_y >= i64::from(canvas_height)
            || off_x + i64::from(tile_w) <= 0
            || off_y + i64::from(tile_h) <= 0
        {
            continue;
        }

        let (src_skip_x, dst_x) = if off_x < 0 {
            ((-off_x) as u32, 0u32)
        } else {
            (0u32, off_x as u32)
        };
        let (src_skip_y, dst_y) = if off_y < 0 {
            ((-off_y) as u32, 0u32)
        } else {
            (0u32, off_y as u32)
        };

        let copy_w = tile_w
            .saturating_sub(src_skip_x)
            .min(canvas_width.saturating_sub(dst_x));
        let copy_h = tile_h
            .saturating_sub(src_skip_y)
            .min(canvas_height.saturating_sub(dst_y));
        if copy_w == 0 || copy_h == 0 {
            continue;
        }
        let src_x_start = tile_frame.crop_left.saturating_add(src_skip_x);
        let src_y_start = tile_frame.crop_top.saturating_add(src_skip_y);
        let src_ys = tile_frame.y_stride();
        let dst_ys = output.y_stride();
        let cw_us = copy_w as usize;

        for row in 0..copy_h {
            let src_off = (src_y_start + row) as usize * src_ys + src_x_start as usize;
            let dst_off = (dst_y + row) as usize * dst_ys + dst_x as usize;
            if src_off + cw_us <= tile_frame.y_plane.len()
                && dst_off + cw_us <= output.y_plane.len()
            {
                output.y_plane[dst_off..dst_off + cw_us]
                    .copy_from_slice(&tile_frame.y_plane[src_off..src_off + cw_us]);
            }
        }
        if chroma_format > 0 && tile_frame.chroma_format == chroma_format {
            let (sub_x, sub_y) = output.chroma_subsampling();
            let c_copy_w = copy_w.div_ceil(sub_x) as usize;
            let c_copy_h = copy_h.div_ceil(sub_y) as usize;
            let c_dst_x = (dst_x / sub_x) as usize;
            let c_dst_y = (dst_y / sub_y) as usize;
            let c_src_x = (src_x_start / sub_x) as usize;
            let c_src_y = (src_y_start / sub_y) as usize;
            let src_cs = tile_frame.c_stride();
            let dst_cs = output.c_stride();
            let max_cw = c_copy_w
                .min(src_cs.saturating_sub(c_src_x))
                .min(dst_cs.saturating_sub(c_dst_x));
            if max_cw > 0 {
                for row in 0..c_copy_h {
                    let src_off = (c_src_y + row) * src_cs + c_src_x;
                    let dst_off = (c_dst_y + row) * dst_cs + c_dst_x;
                    if src_off + max_cw <= tile_frame.cb_plane.len()
                        && dst_off + max_cw <= output.cb_plane.len()
                    {
                        output.cb_plane[dst_off..dst_off + max_cw]
                            .copy_from_slice(&tile_frame.cb_plane[src_off..src_off + max_cw]);
                        output.cr_plane[dst_off..dst_off + max_cw]
                            .copy_from_slice(&tile_frame.cr_plane[src_off..src_off + max_cw]);
                    }
                }
            }
        }
    }
    Ok(output)
}

#[inline]
fn rescale_sample_depth(value: u16, src_bd: u8, dst_bd: u8) -> u16 {
    if src_bd == dst_bd {
        return value;
    }
    let src_max = (1u64 << src_bd.clamp(1, 16)) - 1;
    let dst_max = (1u64 << dst_bd.clamp(1, 16)) - 1;
    let clamped = u64::from(value).min(src_max);
    ((clamped * dst_max + src_max / 2) / src_max) as u16
}

fn decode_alpha_plane(
    container: &HeifContainer<'_>,
    alpha_id: u32,
    primary: &DecodedFrame,
    primary_item: &Item,
    primary_pre_transform_dims: (u32, u32),
    limits: &Limits,
) -> Option<Vec<u16>> {
    let alpha_item = container.get_item(alpha_id)?;
    let mut alpha_frame = decode_item(container, &alpha_item, 0, limits).ok()?;

    if alpha_item.transforms.is_empty()
        && !primary_item.transforms.is_empty()
        && (alpha_frame.cropped_width(), alpha_frame.cropped_height()) == primary_pre_transform_dims
    {
        alpha_frame = apply_transforms(alpha_frame, &primary_item.transforms);
    }

    let pw = primary.cropped_width();
    let ph = primary.cropped_height();
    let aw = alpha_frame.cropped_width();
    let ah = alpha_frame.cropped_height();
    if pw == 0 || ph == 0 || aw == 0 || ah == 0 {
        return None;
    }
    let total = (pw as usize).checked_mul(ph as usize)?;
    let src_bd = alpha_frame.bit_depth;
    let dst_bd = primary.bit_depth;
    let mut out = Vec::with_capacity(total);

    if aw == pw && ah == ph {
        let ys = alpha_frame.crop_top as usize;
        let xs = alpha_frame.crop_left as usize;
        let stride = alpha_frame.y_stride();
        for y in 0..ph as usize {
            let row_off = (ys + y) * stride + xs;
            for x in 0..pw as usize {
                let sample = alpha_frame.y_plane.get(row_off + x).copied().unwrap_or(0);
                out.push(rescale_sample_depth(sample, src_bd, dst_bd));
            }
        }
    } else {
        let stride = alpha_frame.y_stride();
        let ox = alpha_frame.crop_left;
        let oy = alpha_frame.crop_top;
        for dy in 0..ph {
            for dx in 0..pw {
                let sx = (dx as f64) * (aw as f64 - 1.0) / (pw as f64 - 1.0).max(1.0);
                let sy = (dy as f64) * (ah as f64 - 1.0) / (ph as f64 - 1.0).max(1.0);
                let x0 = sx.floor() as u32;
                let y0 = sy.floor() as u32;
                let x1 = (x0 + 1).min(aw - 1);
                let y1 = (y0 + 1).min(ah - 1);
                let fx = sx - x0 as f64;
                let fy = sy - y0 as f64;
                let get = |px: u32, py: u32| -> f64 {
                    let idx = (oy + py) as usize * stride + (ox + px) as usize;
                    alpha_frame.y_plane.get(idx).copied().unwrap_or(0) as f64
                };
                let v = get(x0, y0) * (1.0 - fx) * (1.0 - fy)
                    + get(x1, y0) * fx * (1.0 - fy)
                    + get(x0, y1) * (1.0 - fx) * fy
                    + get(x1, y1) * fx * fy;
                let sample = v.round().clamp(0.0, u16::MAX as f64) as u16;
                out.push(rescale_sample_depth(sample, src_bd, dst_bd));
            }
        }
    }
    Some(out)
}

fn apply_clean_aperture(frame: DecodedFrame, clap: &CleanAperture) -> DecodedFrame {
    let mut f = frame;
    let conf_w = f.cropped_width();
    let conf_h = f.cropped_height();
    if conf_w == 0 || conf_h == 0 {
        return f;
    }
    let clean_w = if clap.width_d > 0 {
        (clap.width_n / clap.width_d).clamp(1, conf_w)
    } else {
        conf_w
    };
    let clean_h = if clap.height_d > 0 {
        (clap.height_n / clap.height_d).clamp(1, conf_h)
    } else {
        conf_h
    };
    if clean_w == conf_w && clean_h == conf_h {
        return f;
    }
    let horiz = if clap.horiz_off_d > 0 {
        (clap.horiz_off_n as f64) / (clap.horiz_off_d as f64)
    } else {
        0.0
    };
    let vert = if clap.vert_off_d > 0 {
        (clap.vert_off_n as f64) / (clap.vert_off_d as f64)
    } else {
        0.0
    };
    let max_crop_x = conf_w - clean_w;
    let max_crop_y = conf_h - clean_h;
    let raw_left = ((max_crop_x as f64) / 2.0 + horiz).round();
    let raw_top = ((max_crop_y as f64) / 2.0 + vert).round();
    let extra_left = if raw_left.is_finite() {
        raw_left.clamp(0.0, max_crop_x as f64) as u32
    } else {
        0
    };
    let extra_top = if raw_top.is_finite() {
        raw_top.clamp(0.0, max_crop_y as f64) as u32
    } else {
        0
    };
    let extra_right = max_crop_x - extra_left;
    let extra_bottom = max_crop_y - extra_top;
    f.crop_left = f.crop_left.saturating_add(extra_left);
    f.crop_right = f.crop_right.saturating_add(extra_right);
    f.crop_top = f.crop_top.saturating_add(extra_top);
    f.crop_bottom = f.crop_bottom.saturating_add(extra_bottom);
    f
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

fn transformed_dimensions(mut width: u32, mut height: u32, transforms: &[Transform]) -> (u32, u32) {
    for transform in transforms {
        match transform {
            Transform::CleanAperture(clap) => {
                if clap.width_d != 0 && width > 0 {
                    width = (clap.width_n / clap.width_d).clamp(1, width);
                }
                if clap.height_d != 0 && height > 0 {
                    height = (clap.height_n / clap.height_d).clamp(1, height);
                }
            }
            Transform::Rotation(rotation) if matches!(rotation.angle, 90 | 270) => {
                std::mem::swap(&mut width, &mut height);
            }
            Transform::Mirror(_) | Transform::Rotation(_) => {}
        }
    }
    (width, height)
}

/// Parse HEIC/HEIF metadata without decoding pixel data.
pub fn get_heic_image_info(data: &[u8]) -> Result<HeicImageInfo, DecodeError> {
    let container = parse_container(data)?;
    let primary = container
        .primary_item()
        .ok_or_else(|| invalid_data("no primary image"))?;

    let has_alpha = !container
        .find_auxiliary_items(primary.id, "urn:mpeg:hevc:2015:auxid:1")
        .is_empty()
        || !container
            .find_auxiliary_items(primary.id, "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha")
            .is_empty();

    let has_exif = container
        .item_infos
        .iter()
        .any(|i| i.item_type == FourCC(*b"Exif"));
    let has_xmp = container.item_infos.iter().any(|i| {
        i.item_type == FourCC(*b"mime")
            && (i.content_type.contains("xmp") || i.content_type.contains("rdf+xml"))
    });
    let has_thumbnail = !container.find_thumbnails(primary.id).is_empty();

    if let Some(ref cfg) = primary.hevc_config {
        if let Ok(info) = hevc::get_info_from_config(&cfg.decoder_config) {
            let (width, height) =
                transformed_dimensions(info.width, info.height, &primary.transforms);
            return Ok(HeicImageInfo {
                width,
                height,
                has_alpha,
                bit_depth: cfg.bit_depth_luma_minus8 + 8,
                chroma_format: cfg.chroma_format,
                has_exif,
                has_xmp,
                has_thumbnail,
            });
        }
    }

    // Grid/iden/iovl: dimensions from ispe
    if primary.kind != ItemKind::Hvc1 {
        if let Some((w, h)) = primary.dimensions {
            let (width, height) = transformed_dimensions(w, h, &primary.transforms);
            let (bit_depth, chroma_format) = tile_format_from_dimg(&container, primary.id, 0);
            return Ok(HeicImageInfo {
                width,
                height,
                has_alpha,
                bit_depth,
                chroma_format,
                has_exif,
                has_xmp,
                has_thumbnail,
            });
        }
    }

    // Fallback: parse raw HEVC stream
    let image_data = container
        .get_item_data(primary.id)
        .ok_or_else(|| invalid_data("missing image data"))?;
    let (raw_w, raw_h, bit_depth, chroma_format) =
        parse_raw_hevc_sps_info(&image_data).map_err(DecodeError::HevcDecode)?;
    let (width, height) = transformed_dimensions(raw_w, raw_h, &primary.transforms);
    Ok(HeicImageInfo {
        width,
        height,
        has_alpha,
        bit_depth,
        chroma_format,
        has_exif,
        has_xmp,
        has_thumbnail,
    })
}

fn tile_format_from_dimg(container: &HeifContainer<'_>, from_id: u32, depth: u32) -> (u8, u8) {
    if depth > 4 {
        return (8, 1);
    }
    for r in &container.item_references {
        if r.reference_type == FourCC::DIMG && r.from_item_id == from_id {
            if let Some(&tile_id) = r.to_item_ids.first() {
                if let Some(tile) = container.get_item(tile_id) {
                    if let Some(ref cfg) = tile.hevc_config {
                        return (cfg.bit_depth_luma_minus8 + 8, cfg.chroma_format);
                    }
                    return tile_format_from_dimg(container, tile_id, depth + 1);
                }
            }
        }
    }
    (8, 1) // fallback
}

/// Decode a HEIC/HEIF file to a raw planar YCbCr frame.
pub fn decode_heic_to_frame(data: &[u8]) -> Result<DecodedFrame, DecodeError> {
    let container = parse_container(data)?;
    let primary = container
        .primary_item()
        .ok_or_else(|| invalid_data("no primary image"))?;
    let raw_primary = decode_item_raw(&container, &primary, 0, &DEFAULT_HEIC_LIMITS)?;
    let pre_transform_dims = (raw_primary.cropped_width(), raw_primary.cropped_height());
    let mut frame = apply_transforms(raw_primary, &primary.transforms);

    // Decode alpha
    let alpha_id = container
        .find_auxiliary_items(primary.id, "urn:mpeg:hevc:2015:auxid:1")
        .first()
        .copied()
        .or_else(|| {
            container
                .find_auxiliary_items(primary.id, "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha")
                .first()
                .copied()
        });
    if let Some(aid) = alpha_id {
        if let Some(alpha) = decode_alpha_plane(
            &container,
            aid,
            &frame,
            &primary,
            pre_transform_dims,
            &DEFAULT_HEIC_LIMITS,
        ) {
            frame.alpha_plane = Some(alpha);
        }
    }
    Ok(frame)
}

/// Decode a HEIC/HEIF file to interleaved pixel data.
pub fn decode_heic(data: &[u8], layout: PixelLayout) -> Result<DecodeOutput, DecodeError> {
    let mut frame = decode_heic_to_frame(data)?;
    frame.release_filter_scratch();
    let width = frame.cropped_width();
    let height = frame.cropped_height();
    let pixels = match layout {
        PixelLayout::Rgb8 => frame.to_rgb(),
        PixelLayout::Rgba8 => frame.to_rgba(),
        PixelLayout::Bgr8 => frame.to_bgr(),
        PixelLayout::Bgra8 => frame.to_bgra(),
    };
    Ok(DecodeOutput {
        data: pixels,
        width,
        height,
        layout,
    })
}

/// Decode the embedded thumbnail from a HEIC/HEIF file, if present.
///
/// Returns `None` when the file contains no thumbnail.
pub fn decode_heic_thumbnail(
    data: &[u8],
    layout: PixelLayout,
) -> Result<Option<DecodeOutput>, DecodeError> {
    let container = parse_container(data)?;
    let primary = container
        .primary_item()
        .ok_or_else(|| invalid_data("no primary image"))?;

    let thumb_ids = container.find_thumbnails(primary.id);
    let Some(&thumb_id) = thumb_ids.first() else {
        return Ok(None);
    };
    let thumb_item = container
        .get_item(thumb_id)
        .ok_or_else(|| invalid_data("thumbnail item not found"))?;
    let mut frame = decode_item(&container, &thumb_item, 0, &DEFAULT_HEIC_LIMITS)?;
    frame.release_filter_scratch();
    let width = frame.cropped_width();
    let height = frame.cropped_height();
    let pixels = match layout {
        PixelLayout::Rgb8 => frame.to_rgb(),
        PixelLayout::Rgba8 => frame.to_rgba(),
        PixelLayout::Bgr8 => frame.to_bgr(),
        PixelLayout::Bgra8 => frame.to_bgra(),
    };
    Ok(Some(DecodeOutput {
        data: pixels,
        width,
        height,
        layout,
    }))
}
