// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Rémy O

use num_bigint::BigInt;
use pyo3::prelude::*;

mod algebra;
mod filter;

#[pymodule]
mod pyroclastic_rust {
    use pyo3::prelude::*;

    #[pymodule]
    mod algebra {
        use pyo3::prelude::*;

        #[pyfunction]
        fn h_approx(d: num_bigint::BigInt, b: u32) -> f64 {
            crate::algebra::h_approx(&d, b)
        }

        #[pyfunction]
        fn smallprimes(b: u32) -> Vec<u32> {
            crate::algebra::smallprimes(b)
        }
    }

    #[pymodule_export]
    use super::merge_relations_cls;
    #[pymodule_export]
    use super::merge_relations_gf2;
}

#[pyfunction]
#[pyo3(signature=(rels, outdir, logger=None),
        text_signature="(rels: list[list[int]], outdir: str | None, logger=None)")]
fn merge_relations_cls(
    py: Python<'_>,
    rels: Vec<Vec<i32>>,
    outdir: Option<String>,
    logger: Option<Py<PyAny>>,
) -> Vec<Vec<(i32, i32)>> {
    let logfunc = |s: String| {
        if let Some(l) = &logger {
            let _ = l.call_method1(py, "info", (s,));
        }
    };
    crate::filter::filter_cls(rels, outdir.as_ref().map(|s| s.as_str()), logfunc)
}

#[pyfunction]
#[pyo3(signature=(n, rels, logger=None),
        text_signature="(n: int, rels: list[tuple[int, int, list]], logger=None)")]
fn merge_relations_gf2(
    py: Python<'_>,
    n: BigInt,
    rels: Vec<(BigInt, Vec<i32>)>,
    logger: Option<Py<PyAny>>,
) -> Vec<(BigInt, BigInt, Vec<i32>)> {
    let logfunc = |s: String| {
        if let Some(l) = &logger {
            let _ = l.call_method1(py, "info", (s,));
        }
    };
    crate::filter::filter_gf2(
        &n,
        rels.into_iter()
            .map(|(x, facs)| (x, 1.into(), facs))
            .collect::<Vec<_>>(),
        logfunc,
    )
}
