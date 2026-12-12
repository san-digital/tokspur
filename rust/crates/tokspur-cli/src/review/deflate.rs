//! Safe pure-Rust RFC 1951 DEFLATE and RFC 1950 zlib decompressor with explicit output size caps.

/// Default maximum decompressed payload size (64 MiB) guarding against decompression bombs.
pub const DEFAULT_MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

const MAX_HUFFMAN_BITS: usize = 15;

const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Computes the RFC 1950 Adler-32 checksum over `bytes`.
pub fn adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in bytes.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Inflates a raw RFC 1951 DEFLATE stream, returning the decompressed bytes.
pub fn inflate_raw(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>, String> {
    let (out, _) = inflate_raw_with_consumed(input, max_output_bytes)?;
    Ok(out)
}

/// Inflates a raw RFC 1951 DEFLATE stream, returning `(decompressed_bytes, consumed_input_bytes)`.
pub fn inflate_raw_with_consumed(
    input: &[u8],
    max_output_bytes: usize,
) -> Result<(Vec<u8>, usize), String> {
    let mut reader = BitReader::new(input);
    let mut out = Vec::new();

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => inflate_stored_block(&mut reader, &mut out, max_output_bytes)?,
            1 => {
                let (lit_tree, dist_tree) = build_fixed_trees()?;
                inflate_huffman_block(
                    &mut reader,
                    &lit_tree,
                    &dist_tree,
                    &mut out,
                    max_output_bytes,
                )?;
            }
            2 => {
                let (lit_tree, dist_tree) = decode_dynamic_trees(&mut reader)?;
                inflate_huffman_block(
                    &mut reader,
                    &lit_tree,
                    &dist_tree,
                    &mut out,
                    max_output_bytes,
                )?;
            }
            _ => return Err("invalid DEFLATE block type 3".to_owned()),
        }
        if bfinal == 1 {
            break;
        }
    }

    reader.align_to_byte();
    Ok((out, reader.byte_pos()))
}

/// Inflates an RFC 1950 zlib-wrapped DEFLATE stream and verifies its big-endian Adler-32 trailer.
pub fn inflate_zlib(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>, String> {
    if input.len() < 6 {
        return Err("truncated zlib stream".to_owned());
    }
    let cmf = input[0];
    let flg = input[1];
    let cm = cmf & 0x0f;
    let cinfo = cmf >> 4;
    if cm != 8 {
        return Err(format!("unsupported zlib compression method {cm}"));
    }
    if cinfo > 7 {
        return Err(format!("invalid zlib window size parameter {cinfo}"));
    }
    let header_word = (u16::from(cmf) << 8) | u16::from(flg);
    if !header_word.is_multiple_of(31) {
        return Err("corrupt zlib header check bits".to_owned());
    }
    if (flg & 0x20) != 0 {
        return Err("zlib preset dictionary is not supported".to_owned());
    }

    let (out, consumed) = inflate_raw_with_consumed(&input[2..], max_output_bytes)?;
    let trailer_start = 2usize
        .checked_add(consumed)
        .ok_or_else(|| "zlib stream offset overflow".to_owned())?;
    let trailer_end = trailer_start
        .checked_add(4)
        .ok_or_else(|| "zlib stream offset overflow".to_owned())?;
    let Some(trailer) = input.get(trailer_start..trailer_end) else {
        return Err("truncated zlib Adler-32 trailer".to_owned());
    };
    let expected = u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let actual = adler32(&out);
    if actual != expected {
        return Err("zlib Adler-32 checksum mismatch".to_owned());
    }
    Ok(out)
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_idx: usize,
    bit_idx: u8,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_idx: 0,
            bit_idx: 0,
        }
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        let Some(&byte) = self.data.get(self.byte_idx) else {
            return Err("unexpected end of DEFLATE stream".to_owned());
        };
        let bit = u32::from((byte >> self.bit_idx) & 1);
        self.bit_idx += 1;
        if self.bit_idx == 8 {
            self.bit_idx = 0;
            self.byte_idx += 1;
        }
        Ok(bit)
    }

    fn read_bits(&mut self, count: u8) -> Result<u32, String> {
        let mut val = 0u32;
        for shift in 0..count {
            let bit = self.read_bit()?;
            val |= bit << shift;
        }
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        if self.bit_idx != 0 {
            self.bit_idx = 0;
            self.byte_idx += 1;
        }
    }

    fn read_exact_bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        self.align_to_byte();
        let end = self
            .byte_idx
            .checked_add(len)
            .ok_or_else(|| "DEFLATE byte range overflow".to_owned())?;
        let Some(slice) = self.data.get(self.byte_idx..end) else {
            return Err("unexpected end of DEFLATE stored block".to_owned());
        };
        self.byte_idx = end;
        Ok(slice)
    }

    const fn byte_pos(&self) -> usize {
        self.byte_idx
    }
}

#[derive(Clone, Copy)]
struct TrieNode {
    children: [Option<u16>; 2],
    symbol: Option<u16>,
}

struct HuffmanTree {
    nodes: Vec<TrieNode>,
    is_empty: bool,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut bl_count = [0u32; MAX_HUFFMAN_BITS + 1];
        let mut max_bits = 0usize;
        for &len in lengths {
            let b = usize::from(len);
            if b > MAX_HUFFMAN_BITS {
                return Err("Huffman code length exceeds 15 bits".to_owned());
            }
            if b > 0 {
                bl_count[b] += 1;
                if b > max_bits {
                    max_bits = b;
                }
            }
        }

        if max_bits == 0 {
            return Ok(Self {
                nodes: vec![TrieNode {
                    children: [None, None],
                    symbol: None,
                }],
                is_empty: true,
            });
        }

        let mut available: i64 = 1;
        for &count in &bl_count[1..=max_bits] {
            available = (available << 1) - i64::from(count);
            if available < 0 {
                return Err("oversubscribed Huffman code table".to_owned());
            }
        }

        let mut next_code = [0u32; MAX_HUFFMAN_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=max_bits {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let mut nodes = Vec::with_capacity(lengths.len().saturating_mul(2).max(2));
        nodes.push(TrieNode {
            children: [None, None],
            symbol: None,
        });

        for (sym_idx, &len) in lengths.iter().enumerate() {
            let bits = usize::from(len);
            if bits == 0 {
                continue;
            }
            let sym_u16 =
                u16::try_from(sym_idx).map_err(|_| "Huffman symbol index overflow".to_owned())?;
            let assigned = next_code[bits];
            next_code[bits] += 1;

            let mut cur = 0usize;
            for step in (0..bits).rev() {
                if nodes[cur].symbol.is_some() {
                    return Err("prefix collision in Huffman tree".to_owned());
                }
                let bit = ((assigned >> step) & 1) as usize;
                if let Some(next_idx) = nodes[cur].children[bit] {
                    cur = usize::from(next_idx);
                } else {
                    let new_idx = u16::try_from(nodes.len())
                        .map_err(|_| "Huffman trie size overflow".to_owned())?;
                    nodes.push(TrieNode {
                        children: [None, None],
                        symbol: None,
                    });
                    nodes[cur].children[bit] = Some(new_idx);
                    cur = usize::from(new_idx);
                }
            }
            if nodes[cur].symbol.is_some()
                || nodes[cur].children[0].is_some()
                || nodes[cur].children[1].is_some()
            {
                return Err("duplicate Huffman code assignment".to_owned());
            }
            nodes[cur].symbol = Some(sym_u16);
        }

        Ok(Self {
            nodes,
            is_empty: false,
        })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16, String> {
        if self.is_empty {
            return Err("attempted to decode symbol from empty Huffman table".to_owned());
        }
        let mut cur = 0usize;
        for _ in 0..MAX_HUFFMAN_BITS {
            let bit = reader.read_bit()? as usize;
            let Some(next) = self.nodes[cur].children[bit] else {
                return Err("unassigned Huffman code in DEFLATE stream".to_owned());
            };
            cur = usize::from(next);
            if let Some(sym) = self.nodes[cur].symbol {
                return Ok(sym);
            }
        }
        Err("unterminated Huffman code in DEFLATE stream".to_owned())
    }
}

fn inflate_stored_block(
    reader: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    max_output_bytes: usize,
) -> Result<(), String> {
    let header = reader.read_exact_bytes(4)?;
    let len = u16::from_le_bytes([header[0], header[1]]);
    let nlen = u16::from_le_bytes([header[2], header[3]]);
    if (len ^ nlen) != 0xffff {
        return Err("corrupt stored block length complement".to_owned());
    }
    let block_len = usize::from(len);
    let new_len = out
        .len()
        .checked_add(block_len)
        .ok_or_else(|| "decompressed output size overflow".to_owned())?;
    if new_len > max_output_bytes {
        return Err(format!(
            "decompressed output exceeds maximum limit of {max_output_bytes} bytes"
        ));
    }
    let payload = reader.read_exact_bytes(block_len)?;
    out.extend_from_slice(payload);
    Ok(())
}

fn build_fixed_trees() -> Result<(HuffmanTree, HuffmanTree), String> {
    let mut lit_lengths = [0u8; 288];
    for item in &mut lit_lengths[0..=143] {
        *item = 8;
    }
    for item in &mut lit_lengths[144..=255] {
        *item = 9;
    }
    for item in &mut lit_lengths[256..=279] {
        *item = 7;
    }
    for item in &mut lit_lengths[280..=287] {
        *item = 8;
    }
    let dist_lengths = [5u8; 32];
    Ok((
        HuffmanTree::from_lengths(&lit_lengths)?,
        HuffmanTree::from_lengths(&dist_lengths)?,
    ))
}

fn decode_dynamic_trees(reader: &mut BitReader<'_>) -> Result<(HuffmanTree, HuffmanTree), String> {
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err("invalid dynamic Huffman table counts".to_owned());
    }

    let mut cl_lengths = [0u8; 19];
    for &slot in CODE_LENGTH_ORDER.iter().take(hclen) {
        cl_lengths[slot] = reader.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lengths)?;

    let total_codes = hlit + hdist;
    let mut combined = Vec::with_capacity(total_codes);
    while combined.len() < total_codes {
        let sym = cl_tree.decode(reader)?;
        match sym {
            0..=15 => combined.push(sym as u8),
            16 => {
                let Some(&prev) = combined.last() else {
                    return Err("dynamic Huffman repeat code 16 has no previous length".to_owned());
                };
                let repeat = reader.read_bits(2)? as usize + 3;
                if combined.len() + repeat > total_codes {
                    return Err("dynamic Huffman code length run overflows table".to_owned());
                }
                combined.resize(combined.len() + repeat, prev);
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                if combined.len() + repeat > total_codes {
                    return Err("dynamic Huffman zero run 17 overflows table".to_owned());
                }
                combined.resize(combined.len() + repeat, 0);
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                if combined.len() + repeat > total_codes {
                    return Err("dynamic Huffman zero run 18 overflows table".to_owned());
                }
                combined.resize(combined.len() + repeat, 0);
            }
            _ => return Err("invalid code-length Huffman symbol".to_owned()),
        }
    }

    let lit_slice = &combined[..hlit];
    if lit_slice.get(256).copied().unwrap_or(0) == 0 {
        return Err("dynamic Huffman table missing end-of-block symbol 256".to_owned());
    }
    let dist_slice = &combined[hlit..total_codes];
    Ok((
        HuffmanTree::from_lengths(lit_slice)?,
        HuffmanTree::from_lengths(dist_slice)?,
    ))
}

fn inflate_huffman_block(
    reader: &mut BitReader<'_>,
    lit_tree: &HuffmanTree,
    dist_tree: &HuffmanTree,
    out: &mut Vec<u8>,
    max_output_bytes: usize,
) -> Result<(), String> {
    loop {
        let sym = usize::from(lit_tree.decode(reader)?);
        if sym < 256 {
            if out.len() >= max_output_bytes {
                return Err(format!(
                    "decompressed output exceeds maximum limit of {max_output_bytes} bytes"
                ));
            }
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else if sym <= 285 {
            let len_idx = sym - 257;
            let extra_len = reader.read_bits(LENGTH_EXTRA[len_idx])? as usize;
            let match_len = LENGTH_BASE[len_idx] + extra_len;

            let dist_sym = usize::from(dist_tree.decode(reader)?);
            if dist_sym >= 30 {
                return Err(format!("invalid DEFLATE distance symbol {dist_sym}"));
            }
            let extra_dist = reader.read_bits(DIST_EXTRA[dist_sym])? as usize;
            let distance = DIST_BASE[dist_sym] + extra_dist;

            if distance == 0 || distance > out.len() {
                return Err("DEFLATE back-reference distance exceeds output history".to_owned());
            }
            let new_len = out
                .len()
                .checked_add(match_len)
                .ok_or_else(|| "decompressed output size overflow".to_owned())?;
            if new_len > max_output_bytes {
                return Err(format!(
                    "decompressed output exceeds maximum limit of {max_output_bytes} bytes"
                ));
            }
            for _ in 0..match_len {
                let b = out[out.len() - distance];
                out.push(b);
            }
        } else {
            return Err(format!("invalid DEFLATE literal/length symbol {sym}"));
        }
    }
    Ok(())
}

/// Encodes `data` as a valid RFC 1951 fixed-Huffman DEFLATE stream (with LZ77 back-references).
pub fn deflate_raw_fixed(data: &[u8]) -> Vec<u8> {
    struct BitWriter {
        buf: Vec<u8>,
        cur: u8,
        bit_pos: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                cur: 0,
                bit_pos: 0,
            }
        }

        fn write_bit(&mut self, bit: u32) {
            self.cur |= ((bit & 1) as u8) << self.bit_pos;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.bit_pos = 0;
            }
        }

        fn write_bits_lsb(&mut self, val: u32, count: u8) {
            for shift in 0..count {
                self.write_bit((val >> shift) & 1);
            }
        }

        fn write_huffman_msb(&mut self, code: u32, len: u8) {
            for shift in (0..len).rev() {
                self.write_bit((code >> shift) & 1);
            }
        }

        fn write_fixed_sym(&mut self, sym: usize) {
            if sym <= 143 {
                self.write_huffman_msb(0x30 + sym as u32, 8);
            } else if sym <= 255 {
                self.write_huffman_msb(0x190 + (sym - 144) as u32, 9);
            } else if sym <= 279 {
                self.write_huffman_msb((sym - 256) as u32, 7);
            } else {
                self.write_huffman_msb(0xc0 + (sym - 280) as u32, 8);
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bit_pos != 0 {
                self.buf.push(self.cur);
            }
            self.buf
        }
    }

    fn encode_len(len: usize) -> (usize, u8, u32) {
        let mut idx = 0usize;
        for (i, &base) in LENGTH_BASE.iter().enumerate() {
            if base <= len {
                idx = i;
            } else {
                break;
            }
        }
        let extra = LENGTH_EXTRA[idx];
        let diff = (len - LENGTH_BASE[idx]) as u32;
        (257 + idx, extra, diff)
    }

    fn encode_dist(dist: usize) -> (u32, u8, u32) {
        let mut idx = 0usize;
        for (i, &base) in DIST_BASE.iter().enumerate() {
            if base <= dist {
                idx = i;
            } else {
                break;
            }
        }
        let extra = DIST_EXTRA[idx];
        let diff = (dist - DIST_BASE[idx]) as u32;
        (idx as u32, extra, diff)
    }

    let mut w = BitWriter::new();
    // BFINAL = 1, BTYPE = 01 (fixed Huffman)
    w.write_bits_lsb(1, 1);
    w.write_bits_lsb(1, 2);

    let mut pos = 0usize;
    while pos < data.len() {
        let window_start = pos.saturating_sub(4096);
        let max_len = (data.len() - pos).min(258);
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if max_len >= 4 {
            for cand in (window_start..pos).rev() {
                if data[cand..cand + 4] != data[pos..pos + 4] {
                    continue;
                }
                let mut mlen = 4usize;
                while mlen < max_len && data[cand + mlen] == data[pos + mlen] {
                    mlen += 1;
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = pos - cand;
                    if best_len == max_len {
                        break;
                    }
                }
            }
        }
        if best_len >= 4 {
            let (lsym, lextra, lbits) = encode_len(best_len);
            w.write_fixed_sym(lsym);
            w.write_bits_lsb(lbits, lextra);
            let (dsym, dextra, dbits) = encode_dist(best_dist);
            w.write_huffman_msb(dsym, 5);
            w.write_bits_lsb(dbits, dextra);
            pos += best_len;
        } else {
            w.write_fixed_sym(usize::from(data[pos]));
            pos += 1;
        }
    }
    w.write_fixed_sym(256);
    w.finish()
}

/// Encodes `data` as an RFC 1950 zlib stream with fixed-Huffman DEFLATE and Adler-32 trailer.
pub fn compress_zlib_fixed(data: &[u8]) -> Vec<u8> {
    let raw = deflate_raw_fixed(data);
    let mut out = Vec::with_capacity(raw.len() + 6);
    out.extend_from_slice(&[0x78, 0x9c]);
    out.extend_from_slice(&raw);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflates_stored_blocks_and_checks_complement() {
        let payload = b"Clause 1: Stored uncompressed DEFLATE payload.";
        let len = payload.len() as u16;
        let nlen = !len;
        let mut stream = vec![0x01]; // BFINAL=1, BTYPE=00
        stream.extend_from_slice(&len.to_le_bytes());
        stream.extend_from_slice(&nlen.to_le_bytes());
        stream.extend_from_slice(payload);

        let decoded = inflate_raw(&stream, DEFAULT_MAX_DECOMPRESSED_BYTES).unwrap();
        assert_eq!(decoded, payload);

        // Corrupt NLEN complement must fail.
        let mut bad = stream.clone();
        bad[3] ^= 0xff;
        let err = inflate_raw(&bad, DEFAULT_MAX_DECOMPRESSED_BYTES).unwrap_err();
        assert!(err.contains("complement"), "err={err}");
    }

    #[test]
    fn inflates_fixed_huffman_and_zlib_roundtrip_with_backreferences() {
        let text = "第1条（目的）本契約は業務委託の条件を定める。".repeat(12)
            + &"The Supplier shall maintain 99.95% uptime. ".repeat(12);
        let raw_deflate = deflate_raw_fixed(text.as_bytes());
        assert!(raw_deflate.len() < text.len() / 3);
        let decoded_raw = inflate_raw(&raw_deflate, DEFAULT_MAX_DECOMPRESSED_BYTES).unwrap();
        assert_eq!(decoded_raw, text.as_bytes());

        let zlib_bytes = compress_zlib_fixed(text.as_bytes());
        let decoded_zlib = inflate_zlib(&zlib_bytes, DEFAULT_MAX_DECOMPRESSED_BYTES).unwrap();
        assert_eq!(decoded_zlib, text.as_bytes());

        // Corrupt Adler-32 trailer must fail.
        let mut bad_adler = zlib_bytes.clone();
        let last = bad_adler.len() - 1;
        bad_adler[last] ^= 0x01;
        let err = inflate_zlib(&bad_adler, DEFAULT_MAX_DECOMPRESSED_BYTES).unwrap_err();
        assert!(err.contains("Adler-32"), "err={err}");
    }

    #[test]
    fn inflates_standard_zlib_dynamic_huffman_stream() {
        // Generated via Python `zlib.compress(..., level=9)` (`BTYPE=10` dynamic Huffman).
        let zlib_dynamic: [u8; 146] = [
            120, 218, 123, 190, 102, 141, 225, 179, 185, 11, 223, 239, 233, 120, 62, 123, 221, 243,
            89, 45, 239, 247, 116, 62, 155, 179, 230, 233, 210, 137, 207, 183, 180, 60, 110, 92,
            255, 108, 233, 218, 167, 221, 51, 159, 46, 159, 242, 98, 197, 244, 199, 141, 235, 128,
            42, 159, 236, 222, 246, 184, 105, 210, 211, 117, 179, 30, 55, 53, 62, 110, 234, 126,
            220, 208, 244, 124, 212, 8, 106, 26, 17, 146, 145, 170, 16, 92, 90, 80, 144, 147, 153,
            90, 164, 80, 156, 145, 152, 147, 163, 144, 155, 152, 153, 87, 2, 196, 10, 150, 150,
            122, 150, 170, 10, 137, 101, 137, 153, 57, 137, 73, 153, 57, 153, 37, 149, 10, 165,
            121, 41, 64, 117, 193, 62, 142, 122, 10, 163, 58, 9, 233, 4, 0, 22, 174, 143, 184,
        ];
        let expected = "第1条（目的）本契約は業務委託の条件を定める。".repeat(6)
            + &"The Supplier shall maintain 99.9% availability under SLA. ".repeat(6);
        let decoded = inflate_zlib(&zlib_dynamic, DEFAULT_MAX_DECOMPRESSED_BYTES).unwrap();
        assert_eq!(std::str::from_utf8(&decoded).unwrap(), expected);

        // Enforce explicit output size cap (bomb guard).
        let capped_err = inflate_zlib(&zlib_dynamic, 100).unwrap_err();
        assert!(capped_err.contains("exceeds maximum limit"));
    }

    #[test]
    fn rejects_truncated_corrupt_and_reserved_streams() {
        assert!(inflate_raw(&[], 1024).is_err());
        // BFINAL=1, BTYPE=11 (reserved block type 3)
        let reserved = [0b0000_0111u8];
        let err = inflate_raw(&reserved, 1024).unwrap_err();
        assert!(err.contains("block type 3"));

        // Bad zlib header check bits
        assert!(inflate_zlib(&[0x78, 0x00, 0x03, 0x00, 0x00, 0x01], 1024).is_err());
        // Truncated zlib stream
        assert!(inflate_zlib(&[0x78, 0x9c, 0x03], 1024).is_err());
        // Preset dictionary flag set (FDICT = 0x20; 0x78bb % 31 == 0)
        let fdict_err =
            inflate_zlib(&[0x78, 0xbb, 0x03, 0x00, 0x00, 0x00, 0x01], 1024).unwrap_err();
        assert!(fdict_err.contains("dictionary"));
    }
}
