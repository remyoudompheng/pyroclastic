//! CPU linear algebra implementations.
//!
//! For integral matrices, the computation is Hermite normal form by Gauss elimination
//! and partial lattice reductions (complexity is roughly O(n³) for fixed precision)
//!
//! This is used only for class numbers less than 64 bits.

use num_bigint::BigInt;
use num_integer::Integer;
#[cfg(test)]
use num_traits::{Euclid, Zero};

const TRACE: bool = false;

pub(crate) fn lattice_index_multiple<F>(mat: &Vec<Vec<BigInt>>, logfunc: F) -> Option<BigInt>
where
    F: Fn(String),
{
    let mut rows = vec![];
    for r in mat.iter() {
        let mut r64: Vec<i64> = vec![];
        for rj in r.iter() {
            r64.push(rj.try_into().ok()?);
        }
        rows.push(r64);
    }

    let t0 = std::time::Instant::now();

    // Sort by increasing norm
    rows.sort_by_cached_key(|r| r.iter().map(|&vi| (vi as i64).pow(2)).sum::<i64>());

    let nc = mat[0].len();
    let mut selidx = vec![];
    let mut selseen = vec![false; rows.len()];
    let mut mat0 = FpMat::new(SMALL_PRIMES[0]);
    let mut matp = vec![];
    // Select rows in 2 passes.
    for i in 0..rows.len() {
        if rows[i][selidx.len()] != 0 && selidx.len() < nc - 1 {
            if mat0.try_addrow(&rows[i]) {
                selseen[i] = true;
                selidx.push(i);
            }
        }
    }
    //eprintln!("sel {selidx:?}");
    while selidx.len() < nc - 1 {
        let l0 = selidx.len();
        for i in 0..rows.len() {
            if !selseen[i] && selidx.len() < nc - 1 {
                if mat0.try_addrow(&rows[i]) {
                    selseen[i] = true;
                    selidx.push(i);
                }
            }
        }
        assert!(selidx.len() > l0, "selidx={selidx:?}");
    }
    assert_eq!(selidx.len(), nc - 1, "{selidx:?}");
    matp.push(mat0);
    let mut gso: GSOMat = Default::default();
    for &sel in &selidx {
        gso.try_addrow(&rows[sel]);
    }
    let mut pidx = 1;

    let mut hmul = BigInt::ZERO;
    for i in 0..nc {
        if !selseen[i] {
            let d0 = matp[0].det(&rows[i]);
            if d0 == 0 {
                continue;
            }
            // Estimate determinant and add more moduli.
            let bound = gso.log2det_bound(&rows[i]);
            let nprimes: usize = (bound / 64.0 + 2.0).round() as usize;
            while matp.len() < nprimes {
                let p = SMALL_PRIMES[pidx];
                pidx += 1;
                let mut mp = FpMat::new(p);
                let mut ok = true;
                for &sel in &selidx {
                    ok &= mp.try_addrow(&rows[sel]);
                }
                if ok {
                    matp.push(mp);
                }
            }
            logfunc(format!(
                "Determinant({i}): log2(det) <= 2^{bound:.3} needs {nprimes} primes"
            ));
            let mut moduli = vec![matp[0].p];
            let mut detp = vec![d0];
            for mp in &matp[1..] {
                let dp = mp.det(&rows[i]);
                moduli.push(mp.p);
                detp.push(dp);
            }
            let dbig = crt(&detp, &moduli);
            if TRACE {
                eprintln!("det {dbig}");
            }
            hmul = hmul.gcd(&dbig);
            if hmul < dbig && hmul.bits() < 128 {
                // Stop after 2 determinants.
                break;
            }
        }
    }
    //eprintln!("sel {selidx:?}");
    logfunc(format!(
        "Lattice index multiple {hmul} computed in {:.3}ms",
        1000. * t0.elapsed().as_secs_f64()
    ));
    Some(hmul)
}

// A Gram-Schmidt orthogonalized matrix.
// In dimension > 48, norms of projected vectors will usually collapse.
// This is still useful to derive an upper bound for their covolume.
#[derive(Default)]
struct GSOMat {
    // Each row is vi - sum(j<i, aj*vj) where vi is the input vector
    rows: Vec<Vec<f64>>,
    norms: Vec<f64>,
}

// Gram-Schmidt is very numerically unstable.
const MIN_GSO_NORM: f64 = 1.0;

impl GSOMat {
    fn try_addrow(&mut self, row: &[i64]) -> bool {
        let dim = row.len();
        let mut red = Vec::from_fn(dim, |i| row[i] as f64);
        self.reduce(&mut red);
        let norm = red.iter().map(|x| x * x).sum();
        if norm < MIN_GSO_NORM {
            // Bad vector projection, skip to avoid small divisors.
            return false;
        }
        self.norms.push(norm);
        self.rows.push(red);
        true
    }

    fn log2det_bound(&self, row: &[i64]) -> f64 {
        // The matrix may store an incomplete basis (small vectors excluded).
        let dim = row.len();
        assert!(self.rows.len() <= dim - 1);

        let mut red = Vec::from_fn(dim, |i| row[i] as f64);
        self.reduce(&mut red);
        // det^2 = product(norm[i]^2)
        // All norms are floored at MIN_GSO_NORM and only give an upper bound.
        let norm: f64 = red.iter().map(|x| x * x).sum::<f64>().max(MIN_GSO_NORM);
        let mut det = norm.log2();
        for &n in &self.norms {
            det += n.log2();
        }
        det += (dim - 1 - self.rows.len()) as f64 * MIN_GSO_NORM.log2();
        det / 2.0
    }

    fn reduce(&self, row: &mut [f64]) {
        let dim = row.len();
        for (i, r) in self.rows.iter().enumerate().rev() {
            // k = <row, vi> / <vi, vi>
            let k = (0..dim).map(|i| row[i] * r[i]).sum::<f64>() / self.norms[i];
            for j in 0..dim {
                // Ah -= k Ai
                row[j] -= k * r[j];
            }
        }
    }
}

#[rustfmt::skip]
const SMALL_PRIMES: [u64; 48] = [
    0x7ffffff900000001, 0x7fffffe900000001, 0x7fffffdb00000001, 0x7fffff9200000001,
    0x7fffff8700000001, 0x7fffff6f00000001, 0x7fffff5000000001, 0x7fffff4400000001,
    0x7fffff1a00000001, 0x7fffff0b00000001, 0x7fffff0300000001, 0x7ffffecc00000001,
    0x7ffffebe00000001, 0x7ffffebb00000001, 0x7ffffeaf00000001, 0x7ffffe9c00000001,
    0x7ffffe9a00000001, 0x7ffffe7800000001, 0x7ffffe7500000001, 0x7ffffe6100000001,
    0x7ffffe2400000001, 0x7ffffe1000000001, 0x7ffffe0000000001, 0x7ffffde900000001,
    0x7ffffdcd00000001, 0x7ffffdb500000001, 0x7ffffd9d00000001, 0x7ffffd8000000001,
    0x7ffffd7600000001, 0x7ffffd4300000001, 0x7ffffd3a00000001, 0x7ffffd3700000001,
    0x7ffffd1f00000001, 0x7ffffd0700000001, 0x7ffffce400000001, 0x7ffffcdd00000001,
    0x7ffffcd400000001, 0x7ffffcc500000001, 0x7ffffcba00000001, 0x7ffffc9e00000001,
    0x7ffffc6c00000001, 0x7ffffc6500000001, 0x7ffffc4500000001, 0x7ffffc4200000001,
    0x7ffffc3f00000001, 0x7ffffc2900000001, 0x7ffffc0800000001, 0x7ffffbdc00000001,
];

// Compute determinants modulo small primes p = A * 2^32 + 1
// By construction: p(p-2) = A^2 2^64 - 1
// -1/p mod 2^64 = p-2
// 1/2^64 mod p = A^2
//
// det M * 2^64 = det (M as Montgomery) * 2^64D
struct FpMat {
    rows: Vec<Vec<u64>>,
    // ai = 1/Mii
    invdiag: Vec<u64>,
    p: u64,
}

impl FpMat {
    fn new(p: u64) -> Self {
        assert_eq!(p as u32, 1);
        assert_eq!(p >> 62, 1);
        FpMat {
            p,
            rows: vec![],
            invdiag: vec![],
        }
    }

    fn reduce(&self, row: &mut [u64]) {
        let dim = row.len();
        let p = self.p;
        for (i, r) in self.rows.iter().enumerate() {
            // k = Ahi / Aii
            let k = mulmod(row[i], self.invdiag[i], p);
            for j in i..dim {
                let k_aij = mulmod(k, r[j], p);
                if row[j] >= k_aij {
                    row[j] -= k_aij;
                } else {
                    row[j] += p - k_aij;
                }
            }
        }
    }

    fn convert(&self, v: &[i64]) -> Vec<u64> {
        let p = self.p;
        Vec::from_fn(
            v.len(),
            |i| if v[i] < 0 { v[i] + p as i64 } else { v[i] } as u64,
        )
    }

    fn try_addrow(&mut self, row: &[i64]) -> bool {
        let p = self.p;
        let mut red = self.convert(row);
        self.reduce(&mut red);
        if red[self.rows.len()] == 0 {
            return false;
        }
        // We want the montgomery inverse: aii -> 2^128/aii mod p
        let ainv = inv_modp(red[self.rows.len()], p);
        let two127 = (1_u128 << 127) % (p as u128);
        let invdiag = (ainv as u128 * 2 * two127) % p as u128;
        self.invdiag.push(invdiag as u64);
        self.rows.push(red);
        true
    }

    fn det(&self, row: &[i64]) -> u64 {
        let p = self.p;
        let dim = row.len();
        assert_eq!(self.rows.len(), dim - 1);

        let mut red = self.convert(row);
        self.reduce(&mut red);
        let mut det = red[dim - 1];
        let r2 = 2 * ((1_u128 << 127) % (p as u128)) as u64;
        for i in 0..(dim - 1) {
            // Multiply by diagonal and by 2^128
            det = mulmod(det, self.rows[i][i], p);
            det = mulmod(det, r2, p);
        }
        det
    }
}

fn inv_modp(x: u64, p: u64) -> u64 {
    let res = (x as i64).extended_gcd(&(p as i64));
    let mut inv = res.x;
    if inv < 0 {
        inv += p as i64;
    }
    inv as u64
}

// Modular multiplication, specialized for 63-bit p = (A<<32) + 1
fn mulmod(x: u64, y: u64, p: u64) -> u64 {
    let pinv = p - 2;
    let xy = x as u128 * y as u128;
    let mp = (xy as u64).wrapping_mul(pinv) as u128 * p as u128;
    let z = ((xy + mp) >> 64) as u64;
    if z >= p {
        z - p
    } else {
        z
    }
}

fn crt(res: &[u64], mods: &[u64]) -> BigInt {
    let mut crt_basis = vec![BigInt::ONE; res.len()];
    for i in 0..res.len() {
        let mut inv: u64 = 1;
        let pi = mods[i];
        for j in 0..res.len() {
            if i != j {
                crt_basis[i] *= BigInt::from(mods[j]);
                let inv_j = inv_modp(mods[j], pi);
                inv = ((inv as u128 * inv_j as u128) % (pi as u128)) as u64;
            }
        }
        crt_basis[i] *= BigInt::from(inv);
    }
    let mut prod = BigInt::ONE;
    for &p in mods {
        prod *= BigInt::from(p);
    }
    let mut det = BigInt::ZERO;
    for (&deti, bi) in res.iter().zip(&crt_basis) {
        det += deti * bi;
    }
    det %= &prod;
    let det = if det > (&prod >> 1) { det - prod } else { det };
    det
}

#[test]
fn test_detfloat() {
    #[rustfmt::skip]
    let mint = [
        [117038766398731, 249604704110371, 169251692300295,  78519755343805],
        [ 75608707288203,  41865609171510, 110254641162589, 145945438458444],
        [ 10875517743403,  63262654471670, 143809383866816, 238160206202200],
        [ 29459107356368, 148044846308876, 131359785322783,  11080853003074_i64],
    ];

    let mut m: GSOMat = Default::default();
    assert!(m.try_addrow(&mint[0][..]));
    assert!(m.try_addrow(&mint[1][..]));
    assert!(m.try_addrow(&mint[2][..]));
    assert_eq!(m.rows.len(), 3);
    let d = m.log2det_bound(&mint[3][..]);
    // Same as 221987918615698755940634228752658282677568169086297891518 above but mod 2^128
    eprintln!("log2(det) <= {d}");
    assert!((d - 187.2).abs() < 0.1);

    use crate::tests::linalg_samples::*;

    #[rustfmt::skip]
    let indices = [
        10, 33, 40, 45, 49, 50, 52, 54, 55, 59, 60, 69, 73, 75, 76, 77, 78, 79, 82, 83,
        84, 85, 86, 88, 90, 91, 92, 93, 94, 95, 97, 98, 99, 100, 101, 104, 106, 107,
        108, 110, 111, 112, 113, 114, 115, 116, 117, 118, // 0
    ];

    let mut m: GSOMat = Default::default();
    for i in indices {
        m.try_addrow(&MATRIX1[i][..]);
    }
    eprintln!("{}/{} rows kept in GSO", m.rows.len(), indices.len());
    // Actual determinant is 63320892090623017737856382 = 2^85.71..
    let d = m.log2det_bound(&MATRIX1[0][..]);
    eprintln!("log2(det) <= {d}");
    assert!(d >= 90.0);

    #[rustfmt::skip]
    let indices = [
        24, 27, 31, 33, 35, 37, 44, 47, 49, 52, 53, 60, 62, 63, 65, 66, 67, 69, 70, 71, 73, 74, 75,
        78, 80, 81, 82, 83, 84, 85, 86, 88, 89, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102,
        103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 120, 121,
        122, 123, 124, 125, 126, // 0
    ];

    let mut m: GSOMat = Default::default();
    for i in indices {
        m.try_addrow(&MATRIX3[i][..]);
    }
    eprintln!("{}/{} rows kept in GSO", m.rows.len(), indices.len());
    // Actual determinant is -2208780129034761556036784747386237507020613389307 = -2^160.5958
    let d = m.log2det_bound(&MATRIX3[0][..]);
    eprintln!("log2(det) <= {d}");
    assert!(d >= 164.0);

    #[rustfmt::skip]
    let indices = [
        30, 31, 32, 39, 40, 43, 46, 47, 48, 50, 55, 58, 64, 65, 66, 67, 68, 71, 77, 79, 80, 82, 83,
        84, 86, 87, 88, 89, 90, 94, 96, 97, 98, 99, 100, 103, 104, 105, 107, 108, 109, 110, 111,
        112, 113, 114, 115, 116, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130,
        131, 132, 133, 134, 135, 136, 137, 138, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149,
        150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167,
        168, 169, 170, 171, 172, 173, 174, 175, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186,
        187, 188, 189, 190, 191, 192, 193, // 10
    ];
    let mut m: GSOMat = Default::default();
    for i in indices {
        m.try_addrow(&MATRIX5[i][..]);
    }
    eprintln!("{}/{} rows kept in GSO", m.rows.len(), indices.len());
    // Actual determinant is 1643757599888245868820123562097184269639869716720768784243800404609529371524416226113 = -2208780129054761556036784747386237507020613389307 = 2^279.759
    let d = m.log2det_bound(&MATRIX5[10][..]);
    eprintln!("log2(det) <= {d}");
    assert!(d >= 284.0);
}

#[test]
fn test_modp() {
    let p = 0x7ffffff900000001;
    let a2 = (p >> 32) * (p >> 32);

    for n in 1..65537 {
        let ninv = inv_modp(n, p);
        assert_eq!((n as u128 * ninv as u128) % (p as u128), 1);

        // Montgomery inverse
        let r2 = ((1_u128 << 127) % (p as u128)) as u64 * 2;
        let ninvm = mulmod(ninv, r2, p);
        assert_eq!(mulmod(n, ninvm, p), 1);
    }

    assert_eq!(
        mulmod(1234, 5678, p) as u128,
        (1234 * 5678 * a2 as u128) % p as u128
    );
    assert_eq!(
        mulmod(12345678, 56781234, p) as u128,
        (12345678 * 56781234 * a2 as u128) % p as u128
    );
}

#[test]
fn test_detp() {
    #[rustfmt::skip]
    let mint = [
        [117038766398731, 249604704110371, 169251692300295,  78519755343805],
        [ 75608707288203,  41865609171510, 110254641162589, 145945438458444],
        [ 10875517743403,  63262654471670, 143809383866816, 238160206202200],
        [ 29459107356368, 148044846308876, 131359785322783,  11080853003074_i64],
    ];

    let p = 0x7ffffff900000001;
    let mut m = FpMat::new(p);
    assert!(m.try_addrow(&mint[0][..]));
    assert!(m.try_addrow(&mint[1][..]));
    assert!(m.try_addrow(&mint[2][..]));
    assert_eq!(m.rows.len(), 3);
    let d = m.det(&mint[3]);
    // Same as 221987918615698755940634228752658282677568169086297891518 above but mod p
    assert_eq!(d, 8355272028992855841);
}

#[test]
fn test_crt() {
    let res = [
        5952270599544109274,
        3207547598380630436,
        5625891913273660416,
        6356969236701740267,
        3857420622621620942,
        7267184162808014400,
        1521941140664550838,
    ];
    let moduli = [
        9223371938070528001,
        9223371877940985857,
        9223371564408373249,
        9223371517163732993,
        9223371414084517889,
        9223371280940531713,
        9223371229400924161,
    ];
    let d = crt(&res, &moduli);
    assert_eq!(
        d.to_string(),
        "999183983643790438487888269707700032765379702021"
    );

    let res = [
        7641432223315748592,
        6211035297627491093,
        2595827199930935996,
        7590469324923011647,
        7966962191235508497,
        8623963385390369612,
        6376069211364603157,
    ];
    let d = crt(&res, &moduli);
    assert_eq!(
        d.to_string(),
        "-826040059832070572425477652003515336720531255259"
    );
}

#[test]
fn test_hnf() {
    use crate::tests::linalg_samples::*;

    fn to_bigmat(m: &[Vec<i64>]) -> Vec<Vec<BigInt>> {
        m.iter()
            .map(|row| Vec::from_fn(row.len(), |i| row[i].into()))
            .collect()
    }

    fn log(s: String) {
        eprintln!("{s}")
    }

    let m: Vec<_> = MATRIX1.iter().map(|r| r.to_vec()).collect();
    let t0 = std::time::Instant::now();
    let h = lattice_index_multiple(&to_bigmat(&m), log).unwrap();
    eprintln!(
        "HNF ({}x{})=>{h} in {:.3}ms",
        MATRIX1.len(),
        MATRIX1[0].len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let (q, r) = h.div_rem_euclid(&BigInt::from(7 * 54342946606301_u64));
    assert!(r.is_zero() && q < BigInt::from(16), "q={q} r={r}");

    let m: Vec<_> = MATRIX2.iter().map(|r| r.to_vec()).collect();
    let t0 = std::time::Instant::now();
    let h = lattice_index_multiple(&to_bigmat(&m), log).unwrap();
    eprintln!(
        "HNF ({}x{})=>{h} in {:.3}ms",
        MATRIX2.len(),
        MATRIX2[0].len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let (q, r) = h.div_rem_euclid(&BigInt::from(559467999654930679_u64));
    assert!(r.is_zero() && q < BigInt::from(16), "q={q} r={r}");

    let m: Vec<_> = MATRIX3.iter().map(|r| r.to_vec()).collect();
    let t0 = std::time::Instant::now();
    let h = lattice_index_multiple(&to_bigmat(&m), log).unwrap();
    eprintln!(
        "HNF {}x{}=>{h} in {:.3}ms",
        MATRIX3.len(),
        MATRIX3[0].len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let (q, r) = h.div_rem_euclid(&BigInt::from(15068743237257058741_u64));
    assert!(r.is_zero() && q < BigInt::from(16), "q={q} r={r}");

    let m: Vec<_> = MATRIX4.iter().map(|r| r.to_vec()).collect();
    let h = lattice_index_multiple(&to_bigmat(&m), log).unwrap();
    eprintln!(
        "HNF {}x{}=>{h} in {:.3}ms",
        MATRIX4.len(),
        MATRIX4[0].len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let (q, r) = h.div_rem_euclid(&BigInt::from(742977716773146557025_u128));
    assert!(r.is_zero() && q < BigInt::from(16));

    let m: Vec<_> = MATRIX5.iter().map(|r| r.to_vec()).collect();
    let h = lattice_index_multiple(&to_bigmat(&m), log).unwrap();
    eprintln!(
        "HNF {}x{}=>{h} in {:.3}ms",
        MATRIX5.len(),
        MATRIX5[0].len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let (q, r) = h.div_rem_euclid(&BigInt::from(70915307240377736289_u128));
    assert!(r.is_zero() && q < BigInt::from(16));

    let m: Vec<_> = MATRIX6.iter().map(|r| r.to_vec()).collect();
    let t0 = std::time::Instant::now();
    let h = lattice_index_multiple(&to_bigmat(&m), log).unwrap();
    eprintln!(
        "HNF {}x{}=>{h} in {:.3}ms",
        MATRIX6.len(),
        MATRIX6[0].len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let (q, r) = h.div_rem_euclid(&BigInt::from(277581384712463748706737_u128));
    assert!(r.is_zero() && q < BigInt::from(16));

    let m: Vec<_> = MATRIX7.iter().map(|r| r.to_vec()).collect();
    let t0 = std::time::Instant::now();
    let h = lattice_index_multiple(&to_bigmat(&m), log).unwrap();
    eprintln!(
        "HNF {}x{}=>{h} in {:.3}ms",
        MATRIX7.len(),
        MATRIX7[0].len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let (q, r) = h.div_rem_euclid(&BigInt::from(368022352024287737054903779_u128));
    assert!(r.is_zero() && q < BigInt::from(16));
}
