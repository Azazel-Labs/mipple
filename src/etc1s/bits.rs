//! Bit streams and Huffman tables of ETC1S data: bits go least significant first, and codes are
//! Deflate's canonical ones, up to 16 bits long, with their lengths run-length and Huffman coded.

/// Longest code.
const MAX_LEN: usize = 16;
/// Most symbols a table's 14-bit count can give.
pub const MAX_SYMS: usize = (1 << 14) - 1;

/// Code length symbols past the lengths 0..=16: (symbol, shortest run, extra bits).
const ZEROS: [(u8, usize, u32); 2] = [(17, 3, 3), (18, 11, 7)];
const REPEATS: [(u8, usize, u32); 2] = [(19, 3, 2), (20, 7, 7)];
/// The order the code lengths' own code lengths are sent in.
const ORDER: [u8; 21] = [17, 18, 19, 20, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 16];

/// Writes bits, least significant first.
#[derive(Default)]
pub struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    #[inline]
    pub fn put(&mut self, v: u32, bits: u32) {
        debug_assert!(bits <= 32 && u64::from(v) < 1 << bits);
        self.acc |= u64::from(v) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    /// Writes `v` in chunks of `chunk` bits, each followed by whether more come.
    pub fn put_vlc(&mut self, mut v: u32, chunk: u32) {
        loop {
            let low = v & ((1 << chunk) - 1);
            v >>= chunk;
            self.put(low | u32::from(v != 0) << chunk, chunk + 1);
            if v == 0 {
                break;
            }
        }
    }

    /// The bytes, the last padded with zeros.
    pub fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// Bits [`BitWriter::put_vlc`] takes.
pub fn vlc_bits(v: u32, chunk: u32) -> u32 {
    let digits = (32 - v.leading_zeros()).div_ceil(chunk).max(1);
    digits * (chunk + 1)
}

/// Reads bits, least significant first; `None` past the end.
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    /// The next 24 bits or more, zeros past the end.
    #[inline]
    fn peek(&self) -> u32 {
        let at = self.pos / 8;
        let mut b = [0u8; 4];
        if let Some(s) = self.data.get(at..) {
            let n = s.len().min(4);
            b[..n].copy_from_slice(&s[..n]);
        }
        u32::from_le_bytes(b) >> (self.pos % 8)
    }

    #[inline]
    fn skip(&mut self, bits: usize) -> Option<()> {
        self.pos += bits;
        (self.pos <= self.data.len() * 8).then_some(())
    }

    /// Up to 24 bits.
    #[inline]
    pub fn get(&mut self, bits: u32) -> Option<u32> {
        debug_assert!(bits <= 24);
        let v = self.peek() & ((1u32 << bits) - 1);
        self.skip(bits as usize)?;
        Some(v)
    }

    /// Reads what [`BitWriter::put_vlc`] writes.
    pub fn get_vlc(&mut self, chunk: u32) -> Option<u32> {
        let (mut v, mut at) = (0u32, 0);
        loop {
            let s = self.get(chunk + 1)?;
            v |= (s & ((1 << chunk) - 1)).checked_shl(at)?;
            at += chunk;
            if s >> chunk == 0 {
                return Some(v);
            }
        }
    }
}

/// A canonical Huffman code: each symbol's length and bit-reversed code.
#[derive(Clone, Debug)]
pub struct Huffman {
    len: Vec<u8>,
    code: Vec<u16>,
}

impl Huffman {
    /// The best code for symbols this frequent, of at most 16 bits. Without any symbols, symbol 0
    /// gets a code, since a table cannot be empty.
    pub fn from_counts(counts: &[u32]) -> Self {
        Self::limited(counts, MAX_LEN)
    }

    fn limited(counts: &[u32], limit: usize) -> Self {
        let mut used: Vec<(u32, u32)> = (0..counts.len())
            .filter(|&s| counts[s] > 0)
            .map(|s| (counts[s], s as u32))
            .collect();
        let mut len = vec![0u8; counts.len().max(1)];
        if used.len() < 2 {
            len[used.first().map_or(0, |u| u.1 as usize)] = 1;
            return Self::from_lengths(len);
        }
        used.sort_unstable();
        // Merge the two lightest nodes until one is left: leaves in order, then the merged nodes,
        // which are made in order of weight too.
        let n = used.len();
        let mut weight: Vec<u64> = used.iter().map(|u| u64::from(u.0)).collect();
        let mut parent = vec![0usize; 2 * n - 1];
        let (mut leaf, mut node) = (0, n);
        for next in n..2 * n - 1 {
            let mut sum = 0;
            for _ in 0..2 {
                let at = if leaf < n && (node >= next || weight[leaf] <= weight[node]) {
                    leaf += 1;
                    leaf - 1
                } else {
                    node += 1;
                    node - 1
                };
                parent[at] = next;
                sum += weight[at];
            }
            weight.push(sum);
        }
        let mut depth = vec![0usize; 2 * n - 1];
        let mut per_len = vec![0usize; limit + 1];
        for i in (0..2 * n - 2).rev() {
            depth[i] = depth[parent[i]] + 1;
            if i < n {
                per_len[depth[i].min(limit)] += 1;
            }
        }
        // Codes cut to `limit` overfill the code space: lengthen the longest shorter ones until it
        // fits.
        let mut space: usize = per_len.iter().enumerate().map(|(l, &c)| c << (limit - l)).sum();
        while space > 1 << limit {
            let l = (1..limit)
                .rev()
                .find(|&l| per_len[l] > 0)
                .expect("symbols fit the limit");
            per_len[l] -= 1;
            per_len[l + 1] += 1;
            space -= 1 << (limit - l - 1);
        }
        // ... and shorten what then can be, so that the code is complete.
        while space < 1 << limit {
            let l = (2..=limit)
                .find(|&l| per_len[l] > 0 && space + (1 << (limit - l)) <= 1 << limit)
                .expect("some code can be shortened");
            per_len[l] -= 1;
            per_len[l - 1] += 1;
            space += 1 << (limit - l);
        }
        // The rarest symbols get the longest codes.
        let mut syms = used.iter();
        for l in (1..=limit).rev() {
            for &(_, s) in syms.by_ref().take(per_len[l]) {
                len[s as usize] = l as u8;
            }
        }
        Self::from_lengths(len)
    }

    fn from_lengths(len: Vec<u8>) -> Self {
        let mut per_len = [0u32; MAX_LEN + 2];
        for &l in &len {
            per_len[l as usize + 1] += u32::from(l > 0);
        }
        // The first code of each length.
        let mut next = [0u32; MAX_LEN + 2];
        for l in 1..=MAX_LEN {
            next[l] = (next[l - 1] + per_len[l]) << 1;
        }
        let code = len
            .iter()
            .map(|&l| {
                if l == 0 {
                    return 0;
                }
                let c = next[l as usize];
                next[l as usize] += 1;
                (c as u16).reverse_bits() >> (16 - l)
            })
            .collect();
        Huffman { len, code }
    }

    /// A symbol's code length; symbols that never occurred count as one of the longest.
    #[inline]
    pub fn bits(&self, sym: usize) -> u32 {
        match self.len.get(sym) {
            Some(&l) if l > 0 => u32::from(l),
            _ => MAX_LEN as u32 + 1,
        }
    }

    #[inline]
    pub fn put(&self, w: &mut BitWriter, sym: usize) {
        debug_assert!(self.len[sym] > 0, "symbol {sym} has no code");
        w.put(u32::from(self.code[sym]), u32::from(self.len[sym]));
    }

    /// Writes the table itself.
    pub fn write(&self, w: &mut BitWriter) {
        let used = self.len.iter().rposition(|&l| l > 0).map_or(0, |i| i + 1);
        debug_assert!((1..=MAX_SYMS).contains(&used));
        let len = &self.len[..used];
        // (symbol, extra value, extra bits)
        let mut syms: Vec<(u8, u32, u32)> = Vec::new();
        // The longest runs `kinds` can give of `n` equal lengths; what is left goes plainly.
        let run = |syms: &mut Vec<(u8, u32, u32)>, kinds: &[(u8, usize, u32); 2], l: u8, mut n: usize| {
            while n > 0 {
                let Some(&(sym, min, extra)) = kinds.iter().rev().find(|k| n >= k.1) else {
                    syms.extend(std::iter::repeat_n((l, 0, 0), n));
                    break;
                };
                let k = n.min(min + (1 << extra) - 1);
                syms.push((sym, (k - min) as u32, extra));
                n -= k;
            }
        };
        for g in len.chunk_by(|a, b| a == b) {
            if g[0] == 0 {
                run(&mut syms, &ZEROS, 0, g.len());
            } else {
                syms.push((g[0], 0, 0));
                run(&mut syms, &REPEATS, g[0], g.len() - 1);
            }
        }
        let mut counts = [0u32; 21];
        for s in &syms {
            counts[s.0 as usize] += 1;
        }
        // Their own lengths take three bits each.
        let small = Self::limited(&counts, 7);
        let sent = ORDER
            .iter()
            .rposition(|&s| small.len[s as usize] > 0)
            .map_or(1, |i| i + 1);
        w.put(used as u32, 14);
        w.put(sent as u32, 5);
        for &s in &ORDER[..sent] {
            w.put(u32::from(small.len[s as usize]), 3);
        }
        for (s, v, extra) in syms {
            small.put(w, s as usize);
            w.put(v, extra);
        }
    }
}

/// Decodes one table's symbols.
pub struct Decoder {
    /// By the next 16 bits: symbol and length (0: no such code).
    table: Vec<(u16, u8)>,
}

impl Decoder {
    /// Reads a table [`Huffman::write`] wrote.
    pub fn read(r: &mut BitReader) -> Option<Self> {
        let used = r.get(14)? as usize;
        let sent = r.get(5)? as usize;
        if used == 0 || !(1..=ORDER.len()).contains(&sent) {
            return None;
        }
        let mut small = vec![0u8; ORDER.len()];
        for &s in &ORDER[..sent] {
            small[s as usize] = r.get(3)? as u8;
        }
        let small = Self::from_lengths(small)?;
        let mut len: Vec<u8> = Vec::with_capacity(used);
        while len.len() < used {
            let s = small.get(r)? as u8;
            let (l, n) = if let Some(&(_, min, extra)) = ZEROS.iter().find(|k| k.0 == s) {
                (0, min + r.get(extra)? as usize)
            } else if let Some(&(_, min, extra)) = REPEATS.iter().find(|k| k.0 == s) {
                let l = *len.last().filter(|&&l| l > 0)?;
                (l, min + r.get(extra)? as usize)
            } else {
                (s, 1)
            };
            if len.len() + n > used {
                return None;
            }
            len.resize(len.len() + n, l);
        }
        Self::from_lengths(len)
    }

    fn from_lengths(len: Vec<u8>) -> Option<Self> {
        let space: usize = len
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1 << (MAX_LEN - l as usize))
            .sum();
        let used = len.iter().filter(|&&l| l > 0).count();
        // Complete, or a lone symbol.
        if used == 0 || space > 1 << MAX_LEN || (space < 1 << MAX_LEN && used > 1) {
            return None;
        }
        let h = Huffman::from_lengths(len);
        let mut table = vec![(0u16, 0u8); 1 << MAX_LEN];
        for (s, (&l, &c)) in h.len.iter().zip(&h.code).enumerate() {
            if l > 0 {
                for t in table.iter_mut().skip(c as usize).step_by(1 << l) {
                    *t = (s as u16, l);
                }
            }
        }
        Some(Decoder { table })
    }

    #[inline]
    pub fn get(&self, r: &mut BitReader) -> Option<usize> {
        let (s, l) = self.table[(r.peek() & 0xFFFF) as usize];
        if l == 0 {
            return None;
        }
        r.skip(l as usize)?;
        Some(s as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(counts: &[u32]) {
        let h = Huffman::from_counts(counts);
        let mut w = BitWriter::default();
        h.write(&mut w);
        let syms: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
        for &s in &syms {
            h.put(&mut w, s);
        }
        w.put_vlc(1_000_003, 4);
        w.put_vlc(0, 7);
        let data = w.finish();
        let mut r = BitReader::new(&data);
        let d = Decoder::read(&mut r).unwrap();
        for &s in &syms {
            assert_eq!(d.get(&mut r), Some(s));
        }
        assert_eq!(r.get_vlc(4), Some(1_000_003));
        assert_eq!(r.get_vlc(7), Some(0));
    }

    #[test]
    fn tables_roundtrip() {
        roundtrip(&[0; 5]);
        roundtrip(&[0, 0, 7]);
        roundtrip(&[1, 1]);
        roundtrip(&[1; 257]);
        // Weights that grow like Fibonacci numbers want codes longer than 16 bits.
        let mut fib = vec![1u32, 1];
        while fib.len() < 40 {
            fib.push(fib[fib.len() - 1] + fib[fib.len() - 2]);
        }
        roundtrip(&fib);
        let mut x = 1u32;
        for n in [2usize, 21, 300, 5000, MAX_SYMS] {
            let c: Vec<u32> = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    if x >> 30 == 0 { (x >> 12) & 0xFFF } else { 0 }
                })
                .collect();
            roundtrip(&c);
        }
    }

    #[test]
    fn codes_are_near_the_entropy() {
        let counts: Vec<u32> = (1..200u32).map(|i| 100_000 / (i * i) + 1).collect();
        let total: f64 = counts.iter().map(|&c| c as f64).sum();
        let h = Huffman::from_counts(&counts);
        let bits: f64 = counts
            .iter()
            .enumerate()
            .map(|(s, &c)| c as f64 * h.bits(s) as f64)
            .sum();
        let entropy: f64 = counts.iter().map(|&c| c as f64 * (total / c as f64).log2()).sum();
        assert!(bits >= entropy && bits < entropy * 1.05, "{bits} {entropy}");
    }

    #[test]
    fn truncated_data_is_none() {
        let mut w = BitWriter::default();
        Huffman::from_counts(&[3, 4, 5, 6, 7, 8]).write(&mut w);
        let data = w.finish();
        for n in 0..data.len() - 1 {
            assert!(Decoder::read(&mut BitReader::new(&data[..n])).is_none());
        }
    }
}
