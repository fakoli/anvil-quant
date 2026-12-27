//! Lossless `CSF`-style block-scale compression (1-bit per-element palette + exact exception arena)
//! with mandatory 0-byte-diff roundtrip verification.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CsfError {
    #[error("CSF lossless roundtrip failed at index {index}: expected {expected}, got {actual}")]
    RoundtripMismatch { index: usize, expected: u8, actual: u8 },
    #[error("corrupt CSF payload: {0}")]
    Corrupt(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CsfEncodedScales {
    pub len: usize,
    pub palette: [u8; 2],
    pub bitmap: Vec<u8>,
    pub exception_indices: Vec<u32>,
    pub exception_values: Vec<u8>,
}

impl CsfEncodedScales {
    pub fn compressed_bytes(&self) -> usize {
        2 + self.bitmap.len() + self.exception_indices.len() * 4 + self.exception_values.len()
    }
}

/// Encodes `u8` block scales (`UE8M0`/`E4M3`) using the two most frequent values as a 1-bit palette
/// and storing rare outliers in an exact exception arena. Asserts bit-exact roundtrip before returning.
pub fn encode_csf_scales(scales: &[u8]) -> Result<CsfEncodedScales, CsfError> {
    if scales.is_empty() {
        return Ok(CsfEncodedScales {
            len: 0,
            palette: [0, 0],
            bitmap: Vec::new(),
            exception_indices: Vec::new(),
            exception_values: Vec::new(),
        });
    }
    let mut freq: HashMap<u8, usize> = HashMap::new();
    for &b in scales {
        *freq.entry(b).or_insert(0) += 1;
    }
    let mut sorted: Vec<(u8, usize)> = freq.into_iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let p0 = sorted[0].0;
    let p1 = sorted.get(1).map(|x| x.0).unwrap_or(p0);

    let mut bitmap = vec![0u8; scales.len().div_ceil(8)];
    let mut exception_indices = Vec::new();
    let mut exception_values = Vec::new();

    for (i, &val) in scales.iter().enumerate() {
        if val == p0 {
            // bit stays 0
        } else if val == p1 {
            bitmap[i / 8] |= 1u8 << (i % 8);
        } else {
            exception_indices.push(i as u32);
            exception_values.push(val);
        }
    }

    let enc = CsfEncodedScales {
        len: scales.len(),
        palette: [p0, p1],
        bitmap,
        exception_indices,
        exception_values,
    };

    // Mandatory 0-byte-diff roundtrip check.
    let decoded = decode_csf_scales(&enc)?;
    for (i, (&exp, &act)) in scales.iter().zip(decoded.iter()).enumerate() {
        if exp != act {
            return Err(CsfError::RoundtripMismatch {
                index: i,
                expected: exp,
                actual: act,
            });
        }
    }
    Ok(enc)
}

pub fn decode_csf_scales(enc: &CsfEncodedScales) -> Result<Vec<u8>, CsfError> {
    if enc.exception_indices.len() != enc.exception_values.len() {
        return Err(CsfError::Corrupt("exception indices/values length mismatch".to_string()));
    }
    let mut out = Vec::with_capacity(enc.len);
    for i in 0..enc.len {
        let byte_idx = i / 8;
        let bit = (enc.bitmap.get(byte_idx).copied().unwrap_or(0) >> (i % 8)) & 1;
        out.push(enc.palette[bit as usize]);
    }
    for (&idx, &val) in enc.exception_indices.iter().zip(enc.exception_values.iter()) {
        let pos = idx as usize;
        if pos >= out.len() {
            return Err(CsfError::Corrupt(format!("exception index {pos} out of bounds")));
        }
        out[pos] = val;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csf_roundtrips_bit_exact_and_compresses_clustered_scales() {
        let mut scales = vec![127u8; 2048];
        for i in (0..2048).step_by(3) {
            scales[i] = 126;
        }
        scales[17] = 121;
        scales[513] = 130;
        let enc = encode_csf_scales(&scales).unwrap();
        assert!(enc.compressed_bytes() < scales.len() / 4);
        let dec = decode_csf_scales(&enc).unwrap();
        assert_eq!(dec, scales);
    }
}
