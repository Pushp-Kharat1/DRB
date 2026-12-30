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
