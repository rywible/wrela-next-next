//! Shared statistical inference & significance harness for Wave R3 remediation:
//!   - `mean_ci95`: Student-t 95% confidence interval across independent seeds
//!   - `mcnemar_p_value`: exact two-sided McNemar binomial p-value on paired binary trials
//!   - `paired_bootstrap_ci_p`: deterministic paired bootstrap CI and two-sided p-value

/// Two-sided Student-t 97.5% quantile (`t_{0.975, df}`) for `df = 1..=30` (normal 1.96 above).
fn t_crit_95(df: usize) -> f64 {
    const TABLE: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ];
    if df == 0 {
        0.0
    } else if df <= 30 {
        TABLE[df - 1]
    } else {
        1.960
    }
}

/// Compute `(mean, half_width_95ci)` across `samples` using Student-t critical value.
pub fn mean_ci95(samples: &[f64]) -> (f64, f64) {
    let n = samples.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = samples.iter().sum::<f64>() / (n as f64);
    if n == 1 {
        return (mean, 0.0);
    }
    let var = samples
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    (mean, t_crit_95(n - 1) * se)
}

fn log_factorial(n: usize) -> f64 {
    let mut s = 0.0f64;
    for k in 2..=n {
        s += (k as f64).ln();
    }
    s
}

/// Standard normal complementary error function `erfc(x)` approximation (Abramowitz & Stegun 7.1.26).
fn erfc_approx(x: f64) -> f64 {
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let r = poly * (-ax * ax).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Two-sided exact McNemar binomial p-value for paired binary trials:
///   - `n01`: method A failed, method B succeeded
///   - `n10`: method A succeeded, method B failed
pub fn mcnemar_p_value(n01: usize, n10: usize) -> f64 {
    let n = n01 + n10;
    if n == 0 {
        return 1.0;
    }
    let k = n01.min(n10);
    if n <= 200 {
        // Exact two-sided binomial sum: 2 * sum_{i=0..=k} C(n, i) * 0.5^n
        let log_nf = log_factorial(n);
        let log_half_n = -(n as f64) * std::f64::consts::LN_2;
        let mut tail = 0.0f64;
        for i in 0..=k {
            let log_c = log_nf - log_factorial(i) - log_factorial(n - i);
            tail += (log_c + log_half_n).exp();
        }
        (2.0 * tail).min(1.0)
    } else {
        // Continuity-corrected normal approximation for large discordant count
        let diff = ((n01 as f64 - n10 as f64).abs() - 1.0).max(0.0);
        let z = diff / (n as f64).sqrt();
        erfc_approx(z / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
    }
}

/// Deterministic paired bootstrap over per-trial scores `a` and `b` (`diff = b - a`).
/// Returns `(mean_diff, ci95_lo, ci95_hi, two_sided_p)`.
pub fn paired_bootstrap_ci_p(
    a: &[f64],
    b: &[f64],
    n_boot: usize,
    seed: u64,
) -> (f64, f64, f64, f64) {
    assert_eq!(a.len(), b.len(), "paired_bootstrap_ci_p requires equal lengths");
    let n = a.len();
    if n == 0 || n_boot == 0 {
        return (0.0, 0.0, 0.0, 1.0);
    }
    let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(&x, &y)| y - x).collect();
    let mean_diff = diffs.iter().sum::<f64>() / (n as f64);

    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_usize = |bound: usize| -> usize {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as usize) % bound
    };

    let mut boot = Vec::with_capacity(n_boot);
    let mut ge_zero = 0usize;
    let mut le_zero = 0usize;
    for _ in 0..n_boot {
        let mut s = 0.0f64;
        for _ in 0..n {
            s += diffs[next_usize(n)];
        }
        let m = s / (n as f64);
        if m >= 0.0 {
            ge_zero += 1;
        }
        if m <= 0.0 {
            le_zero += 1;
        }
        boot.push(m);
    }
    boot.sort_by(|x, y| x.total_cmp(y));
    let lo_idx = ((0.025 * (n_boot as f64)).floor() as usize).min(n_boot - 1);
    let hi_idx = ((0.975 * (n_boot as f64)).ceil() as usize).min(n_boot - 1);
    let p_two = (2.0 * (ge_zero.min(le_zero) as f64 + 1.0) / (n_boot as f64 + 1.0)).min(1.0);
    (mean_diff, boot[lo_idx], boot[hi_idx], p_two)
}
