# Rules, Network Architecture, and MCTS Utility

This document specifies Roost's Environmental Go ruleset, neural network inputs and heads, and MCTS utility functions.

---

## Environmental Go Rules and Representation

* **Standard 9×9 Go rules (Chinese area scoring):** No 4-stone chain ban applies. Simple ko applies to board plays.
* **Parameterized arithmetic coupon stack:** Configured with `CouponConfig{top_coupon, coupon_step, num_coupons}` (`0 <= num_coupons <= 64`, default `coupon_step = 0.5`).
* **83-action policy space:**
  * `0..80`: Board intersections (`row * 9 + col`)
  * `81`: `PASS` (SGF `;B[]` / `;W[]`, GTP `PASS`)
  * `82`: `COUPON` (SGF `;B[zz]` / `;W[zz]`, GTP `COUPON`)
  * `83`: `RESIGN` (outside the policy vector)
* **Coupon and pass rules:**
  * `COUPON` is legal whenever `remaining_coupons > 0`. Playing `COUPON` adds `+top_coupon` (Black) or `-top_coupon` (White) to `coupon_score_diff`, subtracts `coupon_step` from `top_coupon` (clamped at `0.0`), decrements `remaining_coupons` by `1`, resets consecutive passes to `0`, shifts board history, and lifts simple ko.
  * When `remaining_coupons > 0 && top_coupon > 0`, `PASS` is illegal because taking a positive coupon strictly dominates passing and prevents pass-pass loops. When the stack is empty (or `top_coupon == 0`), `PASS` is legal and two consecutive passes end the game.
* **Exact scoring:** `score() = area_score_diff + coupon_score_diff - komi` (Black perspective).

---

## Dual-Head Neural Networks (`net.py`)

### 9-Channel Spatial Input Tensor `[batch, 9, 9, 9]` (`float32`)

C++ (`EncodeFeatures` in [`cpp/src/include/player/Evaluator.h`](../cpp/src/include/player/Evaluator.h), batched by [`NNEvaluator.h`](../cpp/src/include/player/NNEvaluator.h)) and Python (`nn_player.get_nn_input` in [`nn_player.py`](../nn_player.py)) encode identical features bit-for-bit:

| Channel | Content |
|---|---|
| `ch 0` | Current player stones at `t` |
| `ch 1` | Opponent stones at `t` |
| `ch 2` | Current player stones at `t - 1` |
| `ch 3` | Opponent stones at `t - 1` |
| `ch 4` | Turn color (`1.0` Black, `0.0` White) |
| `ch 5` | `top_coupon / 15.0` if `remaining_coupons > 0`, else `0.0` |
| `ch 6` | `coupon_step / 15.0` if `remaining_coupons > 0`, else `0.0` |
| `ch 7` | `1.0` if `remaining_coupons > 0`, else `0.0` |
| `ch 8` | `clip((coupon_score_diff - komi) / 20.0, -3.0, 3.0)` (Black perspective) |

### Architectures and Exported Outputs

Roost supports two residual network architectures in [`net.py`](../net.py):

* **`Net` (`--arch v1`):** Standard dual-head ResNet (`tools/train_loop.py` defaults to `4×48`, 192K parameters; `train_net.py` defaults to `5×64`).
* **`NetV2` (`--arch v2`):** KataGo-style ResNet with global pooling bias blocks, a D4-equivariant policy head, D4-invariant value and score heads, and a training-only ownership head (e.g. `6×64`, 466K parameters).

Both architectures export as a 3-tuple using `torch.jit.script` (`.pt`) or ONNX (`tools/export_onnx.py`):

* `policy_logits`: `[batch, 83]`
* `win_value`: `[batch, 1]` (`tanh` in `[-1, 1]`, Black perspective)
* `score_mean`: `[batch, 1]` linear prediction of normalized remaining score from Black's perspective: `(final_score - (coupon_score_diff - komi)) / 20.0`, equivalently `(final_area_diff + future_coupon_diff) / 20.0`. Subtracting the realized off-board offset `coupon_score_diff - komi` prevents `komi` and past coupons from confounding training targets.

---

## MCTS Utility and Anti-Collapse Defaults

`MCTSPlayer` reconstructs total score as `score_mean * 20.0 + (coupon_score_diff - komi)`, backs up `win_value` and `total_score` running means separately, and evaluates KataGo-style utility during PUCT selection and visit tie-breaking:

$$U = v_{\text{win}} + c_{\text{score}} \tanh\!\left(\frac{s_{\text{total}}}{20}\right)$$

* `c_score` is configurable (default `0.15`; `0.0` uses pure win/loss AlphaZero backup), with a sign flip for White.
* For CGT thermograph probing, `score_only` (`--score-only` in GTP) uses $U = s_{\text{total}} / 20$ and ignores `win_value`. For a fixed evaluator, this keeps PUCT selection invariant to constant `komi` shifts. A trained neural network still observes `coupon_score_diff - komi` on channel 8.

To prevent premature-pass collapse, self-play and GTP search apply these defaults:

* Add dynamic score utility `0.3 · tanh((score − root_score) / 10)` so moves keep a score gradient in decided games.
* Anchor FPU to `max(raw NN, running mean)` with root reduction `0.1` (instead of `0.2`) to explore siblings across turn-flip jumps.
* Score an unvisited game-ending pass reply directly from the terminal score.
* Pass `--skip-after-pass` to [`generate_data.py`](../generate_data.py) from [`tools/train_loop.py`](../tools/train_loop.py) so `passes >= 1` targets do not leak `PASS` priors into `passes == 0` positions.

---

See also: [Building, GTP, and Probing](building_and_gtp.md) · [Training Guide](training.md) · [Benchmarks and Elo History](benchmarks.md)
