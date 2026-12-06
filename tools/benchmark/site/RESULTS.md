# Held-out synthetic surface inspection

A trial evaluates one preselected footprint in one recorded scene. Each of 84 scenes has two paired sensor configurations. The protocol assigned labels before final scoring.

| Sensor input | Final agreement | Exposed or data-degraded subtotal | Mistaken exposure confirmation | Unsuitable → suitable | Unknown → suitable |
|---|---:|---:|---:|---:|---:|
| rgb | 55/84 (65.48%) | 49/78 (62.82%) | 6/6 (100.00%) | 0 | 0 |
| rgb_depth | 78/84 (92.86%) | 78/78 (100.00%) | 0/6 (0.00%) | 0 | 6 |
| pooled | 133/168 (79.17%) | 127/156 (81.41%) | 6/12 (50.00%) | 0 | 6 |

The target requires at least 95% agreement in each full sensor arm. The target was not met.

## Agreement by terrain and optics

| Family (6 worlds each) | RGB correct | RGB + depth correct |
|---|---:|---:|
| plain | 0/6 | 6/6 |
| gentle | 0/6 | 6/6 |
| steep | 5/6 | 6/6 |
| mixed-flat | 0/6 | 6/6 |
| mixed-ramp | 1/6 | 6/6 |
| ledge | 1/6 | 6/6 |
| slope-limit | 6/6 | 6/6 |
| smooth-flat | 6/6 | 6/6 |
| smooth-steep | 6/6 | 6/6 |
| no-baseline | 6/6 | 6/6 |
| cropped | 6/6 | 6/6 |
| covered | 6/6 | 0/6 |
| sparse | 6/6 | 6/6 |
| missing | 6/6 | 6/6 |

| Optical setting (14 worlds each) | RGB correct | RGB + depth correct |
|---|---:|---:|
| clear | 9/14 | 13/14 |
| haze | 9/14 | 13/14 |
| dim | 8/14 | 13/14 |
| overcast | 10/14 | 13/14 |
| smear | 9/14 | 13/14 |
| exposure | 10/14 | 13/14 |

## Confusion counts

| Mode | Expected | Predicted suitable | Predicted unsuitable | Predicted unknown |
|---|---|---:|---:|---:|
| rgb | suitable | 0 | 0 | 18 |
| rgb | unsuitable | 0 | 7 | 11 |
| rgb | unknown | 0 | 0 | 48 |
| rgb_depth | suitable | 30 | 0 | 0 |
| rgb_depth | unsuitable | 0 | 24 | 0 |
| rgb_depth | unknown | 6 | 0 | 24 |

## Error analysis

- rgb worst families: plain, gentle, mixed-flat. Error reasons: `relief_uncertainty_crosses_limit` (14), `insufficient_footprint_coverage` (13), `slope_uncertainty_crosses_limit+relief_uncertainty_crosses_limit` (1), `unresolved_click_geometry` (1).
- rgb_depth worst families: covered. Error reasons: `observed_geometry_within_limits` (6).

Adding depth corrected 29 RGB errors and introduced 6 errors relative to each arm’s independent oracle. It correctly resolved 47 cases where RGB returned unknown. An unknown RGB result can itself be correct when the RGB observations lack evidence.

An opaque cover can conceal unseen support. In the unscored counterexample an exposed slab and a cover over a step have identical sensor inputs. The same mistaken affirmative exposure claim makes depth accept the cover. Withholding the claim produces unknown. The pose control returned suitable for the nominal scene and unknown on a logged 0.20 m lateral displacement.

## Reproduction

Frozen development agreement was 21/28 (75.00%) with RGB and 26/28 (92.86%) with depth. Initial development agreement before estimator changes was 22/28 and 26/28 respectively. Estimator iteration used development worlds only. The recorded final result is the first scoring of the final seeds.

Final evaluator: Python 3.11.4, NumPy 1.26.4, OpenCV 4.8.0, arm64. Optical profiles simulate pixel effects only. The synthetic scenes do not validate real weather, wind physics, grass/cover recognition, or field accuracy.

See [protocol and commands](PROTOCOL.md) and [machine-readable results with individual seed, click, expected class, classification and reasons](final-results.json).

| Evaluated source | SHA-256 |
|---|---|
| `site_assessment/__init__.py` | `28a059c71fe0a3d72d30f047a82e1e94865255aecac17921f55171529b1fd67b` |
| `site_assessment/stereo.py` | `063618e7901c6a9ceb5d67ec18856c100f1a5dcff5de4df4928799b5abe7cec7` |
| `tools/benchmark/site/scenes.py` | `e19e7e071c8b1a51f75d0e966663c2796011a36e1ba509701031528e7bf1686a` |
| `tools/benchmark/site/run.py` | `e6d55cae007bba0dce4381794cdc18a40ffd3ccdc37648c5b5686f7f537236e3` |
