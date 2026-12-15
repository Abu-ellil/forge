//! Scalar elementwise / reduction ops used by the reference forward pass.

/// RMS normalization: `out = x / rms(x) * w`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    let mut ss = 0f32;
    for v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * scale * w[i];
    }
}

pub fn softmax(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// L2 normalization as in llama.cpp's `build_gdn_l2_norm`:
/// `x / sqrt(sum(x^2) + eps)`.
pub fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let mut ss = 0f32;
    for v in x.iter() {
        ss += v * v;
    }
    let scale = 1.0 / (ss + eps).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// Hyper-connection mix collapse: `mixed[d] = mean_s xn[s][d] * sigmoid(gate[s][d])`.
/// `xn`/`gate` are stream-major `[hc][n_embd]`, weights already applied.
pub fn hc_mix_collapse(xn: &[f32], gate: &[f32], hc: usize, n_embd: usize, out: &mut [f32]) {
    debug_assert_eq!(xn.len(), hc * n_embd);
    debug_assert_eq!(gate.len(), hc * n_embd);
    debug_assert_eq!(out.len(), n_embd);
    out.fill(0.0);
    let inv = 1.0 / hc as f32;
    for s in 0..hc {
        for d in 0..n_embd {
            out[d] += xn[s * n_embd + d] * sigmoid(gate[s * n_embd + d]);
        }
    }
    for v in out.iter_mut() {
        *v *= inv;
    }
}

/// Hyper-connection combine: `residual[s][d] += 2*sigmoid(inject[s]) * block_out[d]`.
pub fn hc_combine(residual: &mut [f32], block_out: &[f32], inject: &[f32]) {
    let n_embd = block_out.len();
    debug_assert_eq!(residual.len(), inject.len() * n_embd);
    for (s, &inj) in inject.iter().enumerate() {
        let w = 2.0 * sigmoid(inj);
        for d in 0..n_embd {
            residual[s * n_embd + d] += w * block_out[d];
        }
    }
}

/// One GatedDeltaNet step (scalar-gate form, as in ggml's
/// `ggml_compute_forward_gated_delta_net`).
///
/// `state` is the transposed state `M[j][i] = S[i][j]` in row-major `[d][d]`
/// layout. `gate_log` is the log decay (<= 0), `beta` in (0, 1).
pub fn gated_delta_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate_log: f32,
    beta: f32,
    out: &mut [f32],
) {
    let d = q.len();
    debug_assert_eq!(state.len(), d * d);
    debug_assert_eq!(k.len(), d);
    debug_assert_eq!(v.len(), d);
    debug_assert_eq!(out.len(), d);

    let decay = gate_log.exp();
    for row in state.chunks_exact_mut(d) {
        for x in row.iter_mut() {
            *x *= decay;
        }
    }

    let mut delta = vec![0f32; d];
    for j in 0..d {
        let row = &state[j * d..(j + 1) * d];
        let mut sum = 0f32;
        for i in 0..d {
            sum += row[i] * k[i];
        }
        delta[j] = (v[j] - sum) * beta;
    }
    for j in 0..d {
        let dj = delta[j];
        let row = &mut state[j * d..(j + 1) * d];
        for i in 0..d {
            row[i] += dj * k[i];
        }
    }

    let scale = 1.0 / (d as f32).sqrt();
    for j in 0..d {
        let row = &state[j * d..(j + 1) * d];
        let mut sum = 0f32;
        for i in 0..d {
            sum += row[i] * q[i];
        }
        out[j] = sum * scale;
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// Rotary position embedding, llama/neox "normal" layout: the head vector is
/// split in two halves, element `i` rotates with element `i + d/2`.
pub fn rope(x: &mut [f32], pos: usize, freq_base: f32) {
    let d = x.len();
    let half = d / 2;
    for i in 0..half {
        let theta = pos as f32 * freq_base.powf(-2.0 * i as f32 / d as f32);
        let (s, c) = theta.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [1.0, 2.0, 3.0];
        softmax(&mut x);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(x[2] > x[1] && x[1] > x[0]);
    }

    #[test]
    fn rms_norm_identity_weights() {
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let mut out = [0f32; 2];
        rms_norm(&x, &w, 0.0, &mut out);
        // rms = sqrt((9+16)/2) = sqrt(12.5)
        let rms = 12.5f32.sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6);
        assert!((out[1] - 4.0 / rms).abs() < 1e-6);
    }

    #[test]
    fn rope_preserves_norm() {
        let mut x = [1.0f32, 2.0, -0.5, 0.25];
        let n0: f32 = x.iter().map(|v| v * v).sum();
        rope(&mut x, 7, 10000.0);
        let n1: f32 = x.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-5);
    }

    #[test]
    fn hc_combine_zero_inject_is_residual_add() {
        let mut res = vec![1.0f32, 2.0, 3.0, 4.0]; // 2 streams x 2
        hc_combine(&mut res, &[10.0, 20.0], &[0.0, 0.0]);
        // 2*sigmoid(0) = 1
        assert_eq!(res, vec![11.0, 22.0, 13.0, 24.0]);
    }

    #[test]
    fn hc_mix_collapse_zero_gate() {
        let xn = [2.0f32, 4.0, 6.0, 8.0]; // 2 streams x 2
        let gate = [0.0f32; 4];
        let mut out = [0.0f32; 2];
        hc_mix_collapse(&xn, &gate, 2, 2, &mut out);
        // 0.5 * mean(2,6), 0.5 * mean(4,8)
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn l2_norm_basic() {
        let mut x = [3.0f32, 4.0];
        l2_norm_inplace(&mut x, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-6);
        assert!((x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn gated_delta_step_matches_ggml_semantics() {
        let d = 2;
        let mut state = vec![0.0f32; d * d];
        let mut out = [0.0f32; 2];
        // zero state, beta=1, no decay: writes v along k, reads along q
        gated_delta_step(&mut state, &[1.0, 0.0], &[1.0, 0.0], &[2.0, 0.0], 0.0, 1.0, &mut out);
        assert!((out[0] - 2.0 / std::f32::consts::SQRT_2).abs() < 1e-6);
        assert!(out[1].abs() < 1e-6);
        // decay by half, beta=0 (state only decays): out halves
        gated_delta_step(
            &mut state,
            &[1.0, 0.0],
            &[0.0, 1.0],
            &[0.0, 0.0],
            -std::f32::consts::LN_2,
            0.0,
            &mut out,
        );
        assert!((out[0] - 1.0 / std::f32::consts::SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn sigmoid_softplus_basics() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert!((sigmoid(20.0) - 1.0).abs() < 1e-6);
        assert!(sigmoid(-20.0) < 1e-6);
    }
}
