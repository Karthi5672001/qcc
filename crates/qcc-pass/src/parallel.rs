//! Order-preserving parallel map, with rayon behind the `parallel` feature.

/// Map `f` over `items` and collect the results **in input order**.
///
/// With the `parallel` feature enabled this uses rayon's
/// `par_iter().map().collect()`, which preserves order; without the feature it
/// is a plain sequential map. Either way the result is deterministic, which
/// is what lets planning run in parallel and still produce byte-identical
/// output to serial planning.
pub fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        items.par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        items.iter().map(f).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_preserves_order() {
        let items: Vec<u32> = (0..10_000).collect();
        let out = map(&items, |x| x * 2 + 1);
        let expected: Vec<u32> = items.iter().map(|x| x * 2 + 1).collect();
        assert_eq!(out, expected);
    }
}
