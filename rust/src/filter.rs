// SPDX-License-Identifier: BSD-3-Clause
// SPDX-FileCopyrightText: 2026 Rémy O

use std::cmp::max;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;

use num_bigint::BigInt;

// Merging hyperparameters
const DENSE_LIMIT: u32 = 100;
const MAX_WEIGHT: usize = 100;
const MIN_EXCESS: usize = 256;

// Relations used in class group computations are just sums of prime ideals.
pub type ClsRel = Vec<(i32, i32)>;

pub(crate) fn filter_cls<F>(rels: Vec<Vec<i32>>, outdir: Option<&str>, logfunc: F) -> Vec<ClsRel>
where
    F: Fn(String),
{
    let mut basis: Vec<i32> = Vec::with_capacity(rels.len());
    let mut basis_idx = HashMap::<i32, i32>::new();

    let mut filtered = Vec::with_capacity(rels.len());
    for ideals in rels {
        let mut mapped = Vec::with_capacity(ideals.len());
        for p in ideals {
            let e = if p < 0 { -1 } else { 1 };
            let p = p.abs();
            let idx = if !basis_idx.contains_key(&p) {
                let idx = basis.len() as i32;
                basis.push(p);
                basis_idx.insert(p, idx);
                idx
            } else {
                basis_idx[&p]
            };
            mapped.push((idx, e));
        }
        // Collate exponents
        simplify_rel_int(&mut mapped);
        filtered.push(mapped);
    }

    let mut pivots = vec![];
    for maxmult in [
        4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100,
    ] {
        let ok = merge_cls(&mut filtered, &mut pivots, basis.len(), maxmult, &logfunc);
        if !ok {
            break;
        }
        clear_excess_cls(&mut filtered, basis.len(), 10, &logfunc);
        if filtered.len() > 1000
            && filtered.iter().map(|r| r.len()).sum::<usize>() > filtered.len() * MAX_WEIGHT
        {
            break;
        }
    }
    clear_excess_cls(&mut filtered, basis.len(), 1, &logfunc);

    if let Some(dest) = outdir {
        write_pivots(&format!("{dest}/relations.removed"), &basis, &pivots).unwrap();
        write_rels(&format!("{dest}/relations.filtered"), &basis, &filtered).unwrap();
    }

    let mut newrels = Vec::with_capacity(filtered.len());
    for idxs in filtered {
        let rel: ClsRel = idxs
            .into_iter()
            .map(|(idx, e)| (basis[idx as usize], e))
            .collect();
        newrels.push(rel);
    }
    newrels
}

/// Write removed relations in format p = Product(l^e)
/// in reversed order.
fn write_pivots(
    dest_path: &str,
    basis: &[i32],
    rels: &[(i32, ClsRel)],
) -> Result<(), std::io::Error> {
    let w = File::create(dest_path)?;
    let mut bufw = std::io::BufWriter::new(w);
    let mut line: Vec<u8> = vec![];
    for (pidx, rel) in rels.iter().rev() {
        line.clear();

        write!(&mut line, "{} =", basis[*pidx as usize]).unwrap();
        for &(lidx, e) in rel {
            write!(line, " {}^{e}", basis[lidx as usize]).unwrap();
        }
        line.push(b'\n');
        bufw.write_all(&line)?;
    }
    Ok(())
}

/// Write relations in format Product(l^e) = 1.
fn write_rels(dest_path: &str, basis: &[i32], rels: &[ClsRel]) -> Result<(), std::io::Error> {
    // Write filtered relations
    let w = File::create(dest_path)?;
    let mut bufw = std::io::BufWriter::new(w);
    let mut line: Vec<u8> = vec![];
    for rel in rels {
        line.clear();
        assert!(rel.len() > 0);
        for &(lidx, e) in rel {
            write!(line, " {}^{e}", basis[lidx as usize]).unwrap();
        }
        line.push(b'\n');
        bufw.write_all(&line[1..])?;
    }
    Ok(())
}

fn merge_cls<F>(
    rels: &mut Vec<ClsRel>,
    pivotrels: &mut Vec<(i32, ClsRel)>,
    ncols: usize,
    maxmult: usize,
    logfunc: F,
) -> bool
where
    F: Fn(String),
{
    let mut counts = vec![0_u32; ncols];
    for r in rels.iter() {
        for &(x, _) in r {
            counts[x as usize] += 1;
        }
    }
    let nr = rels.len();
    let nc = counts.iter().filter(|&&x| x != 0).count();
    // Select all pivots and order by increasing multiplicity.
    let mut pivots = vec![];
    for (idx, &c) in counts.iter().enumerate() {
        if 0 < c && c as usize <= maxmult {
            pivots.push(idx as i32);
        }
    }
    pivots.sort_by_key(|&idx| counts[idx as usize]);
    // Build reverse index
    let mut revidx = HashMap::<i32, Vec<usize>>::new();
    for &p in &pivots {
        revidx.insert(p, vec![]);
    }
    for (ridx, r) in rels.iter().enumerate() {
        for &(x, _) in r {
            if counts[x as usize] as usize <= maxmult {
                revidx.get_mut(&x).unwrap().push(ridx);
            }
        }
    }
    let weight = |rel: &ClsRel| -> usize {
        let mut res = 0;
        for &(x, _) in rel {
            if counts[x as usize] < DENSE_LIMIT {
                res += 1;
            }
        }
        res
    };

    // Perform merge
    let mut pivoted = vec![false; ncols];
    let mut n_pivoted = 0;
    let n_pivots = pivots.len();
    for p in pivots {
        if pivoted[p as usize] {
            continue;
        }
        let prels = revidx.get_mut(&p).unwrap();
        prels.retain(|&ridx| rels[ridx].len() > 0);
        if prels.len() == 0 {
            continue; // all eliminated
        }
        prels.sort_by_key(|&ridx| weight(&rels[ridx]));
        // Smallest relation is the pivot
        let pividx = prels[0];
        let mut piv = rels[pividx].clone(); // FIXME: avoid clone?
        assert!(piv.len() > 0);
        // Only pivot if coefficient is ±1
        let piv_coef = piv.iter().find(|&&(idx, _)| idx == p).unwrap().1;
        if piv_coef.abs() != 1 {
            continue;
        }
        //assert!(piv.1.contains(&(p as i32)));
        for &tgt in &prels[1..] {
            let rel_tgt = &mut rels[tgt];
            let tgt_coef = if let Some(tgt_pair) = rel_tgt.iter().find(|&&(idx, _)| idx == p) {
                -piv_coef * tgt_pair.1
            } else {
                continue; // cannot pivot.
            };
            for &(idx, c) in &piv {
                rel_tgt.push((idx, c * tgt_coef));
            }
            simplify_rel_int(rel_tgt);
            if rel_tgt.iter().any(|(_idx, e)| e.unsigned_abs() > 127) {
                // Overflows int8, cannot be used
                // Destroy relation to avoid failures.
                rel_tgt.clear();
                //logfunc(format!("Stop merging: {rel_tgt:?}"));
                return false;
            }
        }
        // Clear pivot
        for &(x, _) in &piv {
            pivoted[x as usize] = true;
        }
        // p = -piv_coef * (piv - p^piv_coef)
        piv.retain(|&(l, _)| l != p);
        for (_l, e) in piv.iter_mut() {
            *e *= -piv_coef;
        }
        pivotrels.push((p, piv));
        rels[pividx].clear();
        n_pivoted += 1;
    }
    rels.retain(|r| r.len() > 0);
    logfunc(format!(
        "{maxmult}-merge: {nc} columns {nr} rows excess={} pivots={n_pivoted}/{n_pivots}",
        nr - nc
    ));
    // Stop elimination if maxmult > nc
    maxmult <= nc
}

pub(crate) fn sparse_to_dense(rels: &Vec<ClsRel>) -> (Vec<i32>, Vec<Vec<BigInt>>) {
    let mut basis: Vec<i32> = Vec::with_capacity(rels.len());
    let mut basis_idx = HashMap::<i32, i32>::new();
    let mut counts = vec![];

    for r in rels {
        for &(p, _e) in r {
            if !basis_idx.contains_key(&p) {
                let idx = basis.len() as i32;
                basis.push(p);
                basis_idx.insert(p, idx);
                counts.push(1);
            } else {
                let idx = basis_idx[&p];
                counts[idx as usize] += 1;
            };
        }
    }

    let nr = rels.len();
    let nc = counts.iter().filter(|&&x| x != 0).count();
    // Select all pivots and order by increasing multiplicity.
    let mut pivots = vec![];
    for (idx, &c) in counts.iter().enumerate() {
        if 0 < c {
            pivots.push(idx as i32);
        }
    }
    assert_eq!(pivots.len(), nc);
    pivots.sort_by_key(|&idx| counts[idx as usize]);
    let mut revidx = vec![0; counts.len()];
    for (idx, p) in pivots.iter().enumerate() {
        revidx[*p as usize] = idx;
    }
    // Convert relations to dense vectors
    let mut dense = Vec::with_capacity(nr);
    for r in rels {
        let mut arr = vec![BigInt::ZERO; nc];
        for (p, e) in r {
            let idx = basis_idx[p];
            arr[revidx[idx as usize]] = BigInt::from(*e);
        }
        dense.push(arr);
    }
    (basis, dense)
}

fn simplify_rel_int(rel: &mut ClsRel) {
    rel.sort();
    for i in 1..rel.len() {
        // Merge duplicates to the right
        if rel[i - 1].0 == rel[i].0 {
            rel[i].1 += rel[i - 1].1;
            rel[i - 1] = (0, 0);
        }
    }
    rel.retain(|&(_, y)| y != 0);
}

fn clear_excess_cls<F>(rels: &mut Vec<ClsRel>, ncols: usize, ratio: usize, logfunc: F) -> usize
where
    F: Fn(String),
{
    let mut counts = vec![0_u32; ncols];
    for r in rels.iter() {
        for &(x, _) in r {
            counts[x as usize] += 1;
        }
    }
    let nr = rels.len();
    let nc = counts.iter().filter(|&&n| n != 0).count();
    let excess = nr - nc;
    if excess <= MIN_EXCESS + ratio {
        return 0;
    }

    let weight = |rel: &ClsRel| -> usize {
        let mut res = 0;
        for &(x, _) in rel {
            if counts[x as usize] < DENSE_LIMIT {
                res += 1;
            }
        }
        res
    };
    let mut idx: Vec<usize> = (0..rels.len()).collect();
    idx.sort_by_key(|&ridx| weight(&rels[ridx]));
    let to_remove = (excess - MIN_EXCESS) / ratio;
    let score_min = weight(&rels[idx[idx.len().saturating_sub(to_remove)]]);
    let score_max = weight(&rels[idx[idx.len() - 1]]);
    for &i in &idx[idx.len().saturating_sub(to_remove)..] {
        rels[i].clear()
    }
    rels.retain(|r| !r.is_empty());
    logfunc(format!(
        "Purged {to_remove} relations with score {score_min}..{score_max}"
    ));
    to_remove
}

// A relation used in factoring: x^2 = y^2 * product(pi) modulo N.
pub type SqRel = (BigInt, BigInt, Vec<i32>);

pub(crate) fn filter_gf2<F>(n: &BigInt, rels: Vec<SqRel>, logfunc: F) -> Vec<SqRel>
where
    F: Fn(String),
{
    let mut basis: Vec<i32> = Vec::with_capacity(rels.len());
    let mut basis_idx = HashMap::<i32, i32>::new();

    let mut remapped_rels = Vec::with_capacity(rels.len());
    for (x, y, facs) in rels {
        let mut mapped = Vec::with_capacity(facs.len());
        for p in facs {
            let idx = if !basis_idx.contains_key(&p) {
                let idx = basis.len() as i32;
                basis.push(p);
                basis_idx.insert(p, idx);
                idx
            } else {
                basis_idx[&p]
            };
            mapped.push(idx);
        }
        remapped_rels.push((x, y, mapped));
    }

    let filtered = _filter_gf2(n, &basis, remapped_rels, logfunc);
    let mut newrels = Vec::with_capacity(filtered.len());
    for (x, y, idxs) in filtered {
        let facs: Vec<i32> = idxs.into_iter().map(|idx| basis[idx as usize]).collect();
        newrels.push((x, y, facs))
    }
    newrels
}

pub(crate) fn _filter_gf2<F>(n: &BigInt, basis: &[i32], rels: Vec<SqRel>, logfunc: F) -> Vec<SqRel>
where
    F: Fn(String),
{
    let mut imax = 0;
    for r in &rels {
        imax = max(imax, r.2.iter().max().copied().unwrap_or(0));
    }
    logfunc(format!("Max column index {imax}"));
    // Merge primes with multiplicity 2 (sum each connected component of the graph).
    let mut counts = vec![0_u32; imax as usize + 1];
    for r in &rels {
        for &x in &r.2 {
            counts[x as usize] += 1;
        }
    }
    let nc = counts.iter().filter(|&&x| x != 0).count();
    let mut edges: HashMap<i32, [i64; 2]> = HashMap::new();
    for (ridx, (_, _, facs)) in rels.iter().enumerate() {
        for &x in facs {
            if counts[x as usize] == 2 {
                if let Some(v) = edges.get_mut(&x) {
                    v[1] = ridx as i64;
                } else {
                    edges.insert(x, [ridx as i64, -1]);
                }
            }
        }
    }
    let mut gr = petgraph::graph::UnGraph::<i64, ()>::new_undirected();
    let mut nodes = vec![];
    for ridx in 0..rels.len() {
        nodes.push(gr.add_node(ridx as i64));
    }
    for &[r1, r2] in edges.values() {
        gr.add_edge(nodes[r1 as usize], nodes[r2 as usize], ());
    }

    let comps = petgraph::algo::tarjan_scc(&gr);
    //println!("{}", comps.len());

    let mut output = vec![];
    let mut n_pivoted = 0;
    for c in comps {
        let mut rel: SqRel = (1.into(), 1.into(), vec![]);
        let clen = c.len();
        for node in c {
            let ridx = gr.node_weight(node).copied().unwrap() as usize;
            mul_rel(n, &mut rel, &rels[ridx]);
        }
        if clen > 1 {
            n_pivoted += clen - 1;
            simplify_rel(n, basis, &mut rel);
        }
        output.push(rel);
    }
    logfunc(format!(
        "2-merge: {nc} columns {} rows excess={} eliminated={n_pivoted}",
        rels.len(),
        rels.len() - nc,
    ));
    for maxmult in [4, 6, 8, 10, 12, 14, 16, 18, 20] {
        merge(n, basis, &mut output, imax as usize + 1, maxmult, &logfunc);
        if output.iter().map(|r| r.2.len()).sum::<usize>() > output.len() * MAX_WEIGHT {
            break;
        }
    }
    clear_excess(&mut output, imax as usize + 1, &logfunc);
    output
}

fn mul_rel(n: &BigInt, x: &mut SqRel, y: &SqRel) {
    x.0 = (&x.0 * &y.0) % n;
    x.1 = (&x.1 * &y.1) % n;
    x.2.extend_from_slice(&y.2);
}

fn simplify_rel(n: &BigInt, basis: &[i32], sqrel: &mut SqRel) {
    let mut y = sqrel.1.clone();
    let rel = &mut sqrel.2;
    rel.sort();
    let mut i = 0;
    let mut j = 0;
    while i < rel.len() {
        if i + 1 < rel.len() && rel[i] == rel[i + 1] {
            y = (y * basis[rel[i] as usize]) % n;
            i += 2
        } else {
            rel[j] = rel[i];
            i += 1;
            j += 1;
        }
    }
    rel.truncate(j);
    sqrel.1 = y;
}

fn merge<F>(
    n: &BigInt,
    basis: &[i32],
    rels: &mut Vec<SqRel>,
    ncols: usize,
    maxmult: usize,
    logfunc: F,
) where
    F: Fn(String),
{
    let mut counts = vec![0_u32; ncols];
    for r in rels.iter() {
        for &x in &r.2 {
            counts[x as usize] += 1;
        }
    }
    let nr = rels.len();
    let nc = counts.iter().filter(|&&n| n != 0).count();
    // Select all pivots and order by increasing multiplicity.
    let mut pivots = vec![];
    for (idx, &c) in counts.iter().enumerate() {
        if 0 < c && c as usize <= maxmult {
            pivots.push(idx);
        }
    }
    pivots.sort_by_key(|&idx| counts[idx]);
    // Build reverse index
    let mut revidx = HashMap::<usize, Vec<usize>>::new();
    for &p in &pivots {
        revidx.insert(p, vec![]);
    }
    for (ridx, r) in rels.iter().enumerate() {
        for &x in &r.2 {
            if counts[x as usize] as usize <= maxmult {
                revidx.get_mut(&(x as usize)).unwrap().push(ridx);
            }
        }
    }
    let weight = |rel: &SqRel| -> usize {
        let mut res = 0;
        for &x in &rel.2 {
            if counts[x as usize] < DENSE_LIMIT {
                res += 1;
            }
        }
        res
    };
    // Perform merge
    let mut pivoted = vec![false; ncols];
    let mut n_pivoted = 0;
    let n_pivots = pivots.len();
    for p in pivots {
        if pivoted[p] {
            continue;
        }
        let prels = revidx.get_mut(&p).unwrap();
        prels.retain(|&ridx| rels[ridx].2.len() > 0);
        if prels.len() == 0 {
            continue; // all eliminated
        }
        prels.sort_by_key(|&ridx| weight(&rels[ridx]));
        // Smallest relation is the pivot
        let pividx = prels[0];
        let piv = rels[pividx].clone(); // FIXME: avoid clone?
        assert!(piv.2.len() > 0);
        assert!(piv.2.contains(&(p as i32)));
        for &tgt in &prels[1..] {
            mul_rel(n, &mut rels[tgt], &piv);
            simplify_rel(n, &basis, &mut rels[tgt]);
        }
        // Clear pivot
        for x in piv.2 {
            pivoted[x as usize] = true;
        }
        rels[pividx].2.clear();
        n_pivoted += 1;
    }
    rels.retain(|r| r.2.len() > 0);
    logfunc(format!(
        "{maxmult}-merge: {nc} columns {nr} rows excess={} pivots={n_pivoted}/{n_pivots}",
        nr - nc
    ));
}

fn clear_excess<F>(rels: &mut Vec<SqRel>, ncols: usize, logfunc: F) -> usize
where
    F: Fn(String),
{
    let mut counts = vec![0_u32; ncols];
    for r in rels.iter() {
        for &x in &r.2 {
            counts[x as usize] += 1;
        }
    }
    let nr = rels.len();
    let nc = counts.iter().filter(|&&n| n != 0).count();
    let excess = nr - nc;
    if excess <= MIN_EXCESS {
        return 0;
    }

    let weight = |rel: &SqRel| -> usize {
        let mut res = 0;
        for &x in &rel.2 {
            if x >= 0 && counts[x as usize] < DENSE_LIMIT {
                res += 1;
            }
        }
        res
    };
    let mut idx: Vec<usize> = (0..rels.len()).collect();
    idx.sort_by_key(|&ridx| weight(&rels[ridx]));
    let to_remove = excess - MIN_EXCESS;
    let score_min = weight(&rels[idx[idx.len().saturating_sub(to_remove)]]);
    let score_max = weight(&rels[idx[idx.len() - 1]]);
    for &i in &idx[idx.len().saturating_sub(to_remove)..] {
        rels[i].2.clear()
    }
    rels.retain(|r| !r.2.is_empty());
    logfunc(format!(
        "Purged {to_remove} relations with score {score_min}..{score_max}"
    ));
    to_remove
}

#[test]
fn test_simplify_rel() {
    let n = BigInt::parse_bytes(b"132494115982510861654357481480382904883", 10).unwrap();
    let basis = vec![
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
        97,
    ];
    #[rustfmt::skip]
    let mut r = (
        BigInt::parse_bytes(b"196698094245409980961861", 10).unwrap(),
        BigInt::from(1),
        vec![
            1,  // dupe
            4,
            7,  // dupe
            9,
            12, // dupe
            15,
            0,
            1,  // dupe
            5,
            7,  // dupe
            8,
            12, // dupe
            13,
        ],
    );
    simplify_rel(&n, &basis, &mut r);
    assert_eq!(
        r.0,
        BigInt::parse_bytes(b"196698094245409980961861", 10).unwrap()
    );
    assert_eq!(r.1, BigInt::from(3 * 19 * 41));
    assert_eq!(r.2, vec![0, 4, 5, 8, 9, 13, 15]);
}

#[test]
fn test_simplify_rel_int() {
    #[rustfmt::skip]
    let mut r = vec![
        // Some primes appear > 2 times
        (1, 3),
        (2, 3),
        (1, 2),
        (3, 3),
        (1, -4),
        (5, 3),
        (3, -3),
        (5, -1),
    ];
    simplify_rel_int(&mut r);
    assert_eq!(r, vec![(1, 1), (2, 3), (5, 2)]);
}
