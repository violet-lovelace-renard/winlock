//! Performance helpers: a fixed-capacity inline vector (no heap), a fast non-cryptographic hasher,
//! and a key interner so each position's key is hashed once and then referred to by a small id.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

// ------------------------------------------------------------------ InlineVec
/// Fixed-capacity vector stored inline. Unused slots are left uninitialised, so creating one is
/// free; T is Copy, so there is nothing to drop.
#[derive(Clone, Copy)]
pub struct InlineVec<T: Copy, const N: usize> {
    len: u32,
    data: [MaybeUninit<T>; N],
}

impl<T: Copy + std::fmt::Debug, const N: usize> std::fmt::Debug for InlineVec<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T: Copy, const N: usize> Default for InlineVec<T, N> {
    #[inline]
    fn default() -> Self {
        InlineVec { len: 0, data: [MaybeUninit::uninit(); N] }
    }
}

impl<T: Copy, const N: usize> InlineVec<T, N> {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
    /// Empty without touching the storage.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
    #[inline]
    pub fn push(&mut self, v: T) {
        assert!((self.len as usize) < N, "InlineVec capacity {} exceeded", N);
        self.data[self.len as usize] = MaybeUninit::new(v);
        self.len += 1;
    }
    /// Push when the caller guarantees capacity (checked in debug builds only).
    #[inline(always)]
    pub fn push_unchecked(&mut self, v: T) {
        debug_assert!((self.len as usize) < N);
        // SAFETY: caller guarantees len < N.
        unsafe { *self.data.get_unchecked_mut(self.len as usize) = MaybeUninit::new(v) };
        self.len += 1;
    }
    #[inline]
    pub fn filled(n: usize, v: T) -> Self {
        assert!(n <= N, "InlineVec capacity {} exceeded", N);
        let mut s = Self::default();
        for i in 0..n {
            s.data[i] = MaybeUninit::new(v);
        }
        s.len = n as u32;
        s
    }
    pub fn from_slice(v: &[T]) -> Self {
        let mut s = Self::default();
        for &x in v {
            s.push(x);
        }
        s
    }
}

impl<T: Copy, const N: usize> Deref for InlineVec<T, N> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        // SAFETY: the first `len` slots are initialised.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr() as *const T, self.len as usize) }
    }
}

impl<T: Copy, const N: usize> DerefMut for InlineVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: the first `len` slots are initialised.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_mut_ptr() as *mut T, self.len as usize) }
    }
}

impl<T: Copy, const N: usize> FromIterator<T> for InlineVec<T, N> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        let mut s = Self::default();
        for x in it {
            s.push(x);
        }
        s
    }
}

// ------------------------------------------------------------------ Fx hasher
/// FxHash (as used inside rustc): fast and good enough for internal tables.
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl Fx {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(SEED);
    }
}

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        let r = chunks.remainder();
        if !r.is_empty() {
            let mut b = [0u8; 8];
            b[..r.len()].copy_from_slice(r);
            self.add(u64::from_le_bytes(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

pub type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

pub fn fxmap<K, V>() -> FxMap<K, V> {
    HashMap::with_hasher(BuildHasherDefault::<Fx>::default())
}

// ------------------------------------------------------------------ key interner
/// Maps each distinct position key to a dense id. Keys are compared in full, so ids are exact.
pub struct Interner {
    map: FxMap<Box<[i64]>, u32>,
}

impl Interner {
    pub fn new() -> Self {
        Interner { map: fxmap() }
    }
    #[inline]
    pub fn id(&mut self, key: &[i64]) -> u32 {
        if let Some(&id) = self.map.get(key) {
            return id;
        }
        let id = self.map.len() as u32;
        self.map.insert(key.into(), id);
        id
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

impl Default for Interner {
    fn default() -> Self {
        Self::new()
    }
}
