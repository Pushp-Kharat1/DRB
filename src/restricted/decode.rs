//! Enforce schema ceilings while decoding, independent of JSON field order.
//! Final validation still requires exact lengths and cross-field consistency.
use serde::{
    de::{Error, IgnoredAny, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use std::{fmt, marker::PhantomData};

pub(crate) fn bounded<'de, D: Deserializer<'de>, T: Deserialize<'de>, const N: usize>(
    d: D,
) -> Result<Vec<T>, D::Error> {
    struct Items<T, const N: usize>(PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for Items<T, N> {
        type Value = Vec<T>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "at most {N} entries")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            let mut out = Vec::new();
            while out.len() < N {
                let Some(item) = seq.next_element()? else {
                    return Ok(out);
                };
                out.try_reserve(1).map_err(A::Error::custom)?;
                out.push(item);
            }
            if seq.next_element::<IgnoredAny>()?.is_some() {
                return Err(A::Error::invalid_length(N + 1, &self));
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Items::<T, N>(PhantomData))
}

pub(crate) fn edges<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<f64>>, D::Error> {
    #[derive(Deserialize)]
    #[serde(transparent)]
    struct Row(#[serde(deserialize_with = "bounded::<_,_,33>")] Vec<f64>);
    Ok(bounded::<_, Row, 4096>(d)?
        .into_iter()
        .map(|r| r.0)
        .collect())
}

pub(super) struct Output(pub Vec<u8>);
impl std::io::Write for Output {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > super::MAX_BYTES - self.0.len() {
            return Err(std::io::Error::other("model exceeds diagnostic limit"));
        }
        self.0
            .try_reserve(bytes.len())
            .map_err(std::io::Error::other)?;
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(super) struct Size(pub usize);
impl std::io::Write for Size {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > super::MAX_BYTES - self.0 {
            return Err(std::io::Error::other("model exceeds diagnostic limit"));
        }
        self.0 += bytes.len();
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn schema_limits() {
    let decode = |s: &str| bounded::<_, u8, 2>(&mut serde_json::Deserializer::from_str(s));
    assert_eq!(decode("[0,1]").unwrap(), [0, 1]);
    assert!(decode("[0,1,2]").is_err());
    for n in [33, 34] {
        let text = serde_json::to_string(&[vec![0.; n]]).unwrap();
        assert_eq!(
            edges(&mut serde_json::Deserializer::from_str(&text)).is_ok(),
            n == 33
        );
    }
}

// The per-array decoder limits the current uncommitted tree. Charge all
// six equally sized node arrays as one slot per index, plus feature indices,
// before retaining the tree. These are the existing fit budgets.
#[derive(Default)]
struct Budget {
    slots: usize,
    features: usize,
}
impl Budget {
    fn charge(&mut self, slots: usize, features: usize) -> Option<()> {
        let next = self.slots.checked_add(slots)?;
        let indices = self.features.checked_add(features)?;
        if next > 1_000_000 || indices > 2_000_000 {
            return None;
        }
        self.slots = next;
        self.features = indices;
        Some(())
    }
}
pub(super) fn trees<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Vec<super::OptimizedTreeShannon>, D::Error> {
    struct Forest;
    impl<'de> Visitor<'de> for Forest {
        type Value = Vec<super::OptimizedTreeShannon>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("bounded fitted trees")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            let mut budget = Budget::default();
            while out.len() < 10_000 {
                let Some(tree) = seq.next_element::<super::OptimizedTreeShannon>()? else {
                    return Ok(out);
                };
                tree.release_slots()
                    .and_then(|slots| budget.charge(slots, tree.feature_indices.len()))
                    .ok_or_else(|| {
                        A::Error::custom("invalid tree dimensions or aggregate capacity")
                    })?;
                out.try_reserve(1).map_err(A::Error::custom)?;
                out.push(tree);
            }
            if seq.next_element::<IgnoredAny>()?.is_some() {
                return Err(A::Error::invalid_length(10001, &self));
            }
            Ok(out)
        }
    }
    d.deserialize_seq(Forest)
}
#[test]
fn cumulative_limits() {
    let mut b = Budget::default();
    assert_eq!(b.charge(999_999, 1_999_999), Some(()));
    assert!(b.charge(2, 1).is_none());
    assert!(b.charge(1, 2).is_none());
    assert!(b.charge(usize::MAX, 1).is_none());
    assert!(b.charge(1, usize::MAX).is_none());
    assert_eq!(b.charge(1, 1), Some(()));
}
