//! Find the bracket that closes an array, 64 bytes at a time.
//!
//! This is the first stage of simdjson, cut down to what the scanner needs: classify a
//! block of 64 bytes into bitmasks (quotes, backslashes, opening and closing brackets),
//! work out which bytes are inside strings with a prefix XOR over the unescaped quotes,
//! and count the brackets outside strings. Only when a block could contain the closing
//! bracket are its brackets walked one by one.

/// Bracket-matching state carried from one chunk to the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Brackets {
    /// Brackets opened and not yet closed, the outermost one included.
    pub open: u32,
    pub in_string: bool,
    /// The previous byte was an unescaped backslash, so the next byte is escaped.
    pub escaped: bool,
}

impl Brackets {
    /// State just after the outermost `[` or `{`.
    pub fn new() -> Self {
        Self {
            open: 1,
            in_string: false,
            escaped: false,
        }
    }

    /// Index of the byte that closes the outermost bracket, if it's in `buf`. Otherwise the
    /// state is updated to continue with the next chunk.
    pub fn find_close(&mut self, buf: &[u8]) -> Option<usize> {
        let (blocks, rest) = buf.as_chunks::<64>();
        let mut offset = 0;
        for block in blocks {
            if let Some(i) = self.block(block) {
                return Some(offset + i);
            }
            offset += 64;
        }
        self.scalar(rest).map(|i| offset + i)
    }

    /// Byte-at-a-time version: used for the tail of a chunk, and as the reference in tests.
    pub fn scalar(&mut self, buf: &[u8]) -> Option<usize> {
        for (i, &b) in buf.iter().enumerate() {
            if self.escaped {
                self.escaped = false;
            } else if b == b'\\' {
                self.escaped = true;
            } else if b == b'"' {
                self.in_string = !self.in_string;
            } else if !self.in_string {
                match b {
                    b'[' | b'{' => self.open += 1,
                    b']' | b'}' => {
                        self.open -= 1;
                        if self.open == 0 {
                            return Some(i);
                        }
                    }
                    _ => {}
                }
            }
        }
        None
    }

    fn block(&mut self, block: &[u8; 64]) -> Option<usize> {
        let m = classify(block);
        let escaped = escaped_bytes(m.backslash, &mut self.escaped);
        let quotes = m.quote & !escaped;
        // Bits from each opening quote (inclusive) to its closing quote (exclusive).
        let carry = if self.in_string { !0 } else { 0 };
        let in_string = prefix_xor(quotes) ^ carry;
        self.in_string = in_string >> 63 == 1;
        // Escaped brackets only occur outside strings in invalid JSON; ignore them like
        // the scalar version does.
        let open = m.open & !in_string & !escaped;
        let close = m.close & !in_string & !escaped;

        let n_close = close.count_ones();
        if n_close < self.open {
            // Even if every close came first, the outermost bracket stays open.
            self.open = self.open + open.count_ones() - n_close;
            return None;
        }
        let mut brackets = open | close;
        while brackets != 0 {
            let i = brackets.trailing_zeros();
            if close >> i & 1 == 1 {
                self.open -= 1;
                if self.open == 0 {
                    return Some(i as usize);
                }
            } else {
                self.open += 1;
            }
            brackets &= brackets - 1;
        }
        None
    }
}

impl Default for Brackets {
    fn default() -> Self {
        Self::new()
    }
}

/// One bit per byte of a 64-byte block.
struct Masks {
    quote: u64,
    backslash: u64,
    /// `[` or `{`
    open: u64,
    /// `]` or `}`
    close: u64,
}

// `[` 0x5B and `{` 0x7B differ only in bit 0x20, as do `]` 0x5D and `}` 0x7D, so one
// comparison after OR-ing in 0x20 finds both.
const OPEN: u8 = b'{';
const CLOSE: u8 = b'}';

#[cfg(target_arch = "aarch64")]
fn classify(block: &[u8; 64]) -> Masks {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of the aarch64 baseline, and the loads read 4 × 16 bytes of a
    // 64-byte array.
    unsafe {
        let p = block.as_ptr();
        let v = [
            vld1q_u8(p),
            vld1q_u8(p.add(16)),
            vld1q_u8(p.add(32)),
            vld1q_u8(p.add(48)),
        ];
        let weights: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let weights = vld1q_u8(weights.as_ptr());
        // Compress four 16-lane comparison results into 64 bits.
        let movemask = |c: [uint8x16_t; 4]| -> u64 {
            let s0 = vpaddq_u8(vandq_u8(c[0], weights), vandq_u8(c[1], weights));
            let s1 = vpaddq_u8(vandq_u8(c[2], weights), vandq_u8(c[3], weights));
            let s = vpaddq_u8(s0, s1);
            let s = vpaddq_u8(s, s);
            vgetq_lane_u64(vreinterpretq_u64_u8(s), 0)
        };
        let eq = |byte: u8| movemask(v.map(|x| vceqq_u8(x, vdupq_n_u8(byte))));
        let lower = v.map(|x| vorrq_u8(x, vdupq_n_u8(0x20)));
        let eq_lower = |byte: u8| movemask(lower.map(|x| vceqq_u8(x, vdupq_n_u8(byte))));
        Masks {
            quote: eq(b'"'),
            backslash: eq(b'\\'),
            open: eq_lower(OPEN),
            close: eq_lower(CLOSE),
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn classify(block: &[u8; 64]) -> Masks {
    // Portable fallback: branch-free, so the compiler can vectorize it.
    let mut m = Masks {
        quote: 0,
        backslash: 0,
        open: 0,
        close: 0,
    };
    for (i, &b) in block.iter().enumerate() {
        let bit = 1u64 << i;
        let lower = b | 0x20;
        m.quote |= bit * (b == b'"') as u64;
        m.backslash |= bit * (b == b'\\') as u64;
        m.open |= bit * (lower == OPEN) as u64;
        m.close |= bit * (lower == CLOSE) as u64;
    }
    m
}

/// Bytes escaped by a backslash. Backslashes are rare, so this walks them one by one.
fn escaped_bytes(mut backslash: u64, carry: &mut bool) -> u64 {
    let mut escaped = 0;
    if *carry {
        escaped = 1;
        backslash &= !1;
    }
    *carry = false;
    while backslash != 0 {
        let i = backslash.trailing_zeros();
        if i == 63 {
            *carry = true;
            break;
        }
        escaped |= 1 << (i + 1);
        // The escaped byte, even if it's a backslash, doesn't escape anything.
        backslash &= !(0b11 << i);
    }
    escaped
}

/// Bit i of the result is the XOR of bits 0..=i of `x`.
fn prefix_xor(mut x: u64) -> u64 {
    x ^= x << 1;
    x ^= x << 2;
    x ^= x << 4;
    x ^= x << 8;
    x ^= x << 16;
    x ^= x << 32;
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*, so the tests need no dependencies.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    #[test]
    fn blocks_agree_with_scalar() {
        let alphabet = b"\"\\[]{}a ";
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..20_000 {
            let len = (rng.next() % 300) as usize;
            // Bias towards brackets that open, so that closes don't always come first.
            let buf: Vec<u8> = (0..len)
                .map(|_| match rng.next() % 16 {
                    0..=2 => b'[',
                    3..=4 => b'{',
                    n => alphabet[n as usize % alphabet.len()],
                })
                .collect();
            let start = Brackets {
                open: 1 + (rng.next() % 4) as u32,
                in_string: rng.next().is_multiple_of(2),
                escaped: rng.next().is_multiple_of(4),
            };
            let (mut fast, mut slow) = (start, start);
            let (f, s) = (fast.find_close(&buf), slow.scalar(&buf));
            assert_eq!(f, s, "{:?} from {start:?}", String::from_utf8_lossy(&buf));
            if s.is_none() {
                assert_eq!(
                    fast,
                    slow,
                    "{:?} from {start:?}",
                    String::from_utf8_lossy(&buf)
                );
            }
        }
    }

    #[test]
    fn escapes_across_blocks() {
        // A run of backslashes ending exactly at a block boundary.
        for run in 0..6 {
            let mut buf = vec![b' '; 64 - run];
            buf[0] = b'"';
            buf.extend(std::iter::repeat_n(b'\\', run));
            buf.extend_from_slice(b"\"]\"]");
            buf.extend(vec![b' '; 64]);
            let (mut fast, mut slow) = (Brackets::new(), Brackets::new());
            assert_eq!(fast.find_close(&buf), slow.scalar(&buf), "run of {run}");
        }
    }
}
