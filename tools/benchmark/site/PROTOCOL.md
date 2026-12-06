# Recorded surface benchmark

The protocol fixes the independent oracle and both seed sets before final scoring. The inspection point is supplied. Each family has two development worlds and six final worlds, with independent procedural textures, terrain orientation/offset, and click jitter. Each world is assessed with reference RGB + two additional images and again with the same RGB plus aligned reference depth. Counts are 28/84 worlds and 56/168 decisions. The six ordered final optical settings are clear, attenuated contrast (haze proxy), dim, tinted overcast, motion blur, and clear with changed exposure. Development uses clear and attenuated contrast. These are synthetic optics. The renderer has no weather dynamics, wind field, rotor loads, water, or physical camera. Motion blur approximates image smear only.

| Family | Reference geometry or missing evidence | RGB | RGB + depth |
|---|---|---|---|
| plain | Flat | suitable | suitable |
| gentle | 3 degree plane | suitable | suitable |
| steep | 18 degree plane | unsuitable | unsuitable |
| mixed-flat | 18 degree ramp starts outside selected disk | suitable | suitable |
| mixed-ramp | Disk lies on 18 degree side of a flat/ramp join | unsuitable | unsuitable |
| ledge | Disk crosses 22 cm step | unsuitable | unsuitable |
| slope-limit | Plane at nominal 8 degree limit, finite measurement uncertainty | unknown | unknown |
| smooth-flat | Featureless plane, valid depth | unknown | suitable |
| smooth-steep | Featureless 18 degree ramp, valid depth | unknown | unsuitable |
| no-baseline | Identical camera positions, flat | unknown | suitable |
| cropped | Disk extends outside image | unknown | unknown |
| covered | Opaque cover obscures underlying support | unknown | unknown |
| sparse | Featureless terrain; central depth observations unavailable | unknown | unknown |
| missing | Black camera frames; supplied depth is missing across disk | unknown | unknown |

The 0.5 m disk, 8 degree slope and 0.08 m relief limits are fixed in advance. The step exceeds the relief limit even after removal of a local best-fit plane. All trials use the same operator assertion that the surface is exposed. The covered family deliberately violates this premise to test the effect of mistaken confirmation. The classifier sees no case-specific assertion or truth flags. Coverage and exposure limitations take precedence over clear terrain in these cases. Oracle classes come from this table, independent of measured estimator outputs. Measurements at the slope limit cannot resolve the decision with finite uncertainty. A single erroneous suitable verdict on an unsuitable example is counted explicitly. Overall and per-modality agreement counts all three classes. Report all families, optical slices, confusion counts, and worst family. The 95% target is evaluated independently in each modality. Paired modalities and same-family worlds share structure, so counts are descriptive and do not establish a real-world accuracy rate.

The final split starts at seed 920000 and development at 410000. Keep final scoring separate from development iteration. Any corrective iteration after seeing a final result requires disclosing that result and creating a new independently predeclared holdout. The final test can be rerun for reproduction.

## Reproduction

From the repository root, use Python 3.11+ with NumPy and the site assessment package dependencies installed.

```sh
python tools/benchmark/site/run.py --split development --output /tmp/site-development.json
python tools/benchmark/site/run.py --split final --output /tmp/site-final.json
python tools/benchmark/site/run.py --example /tmp/example.npz
python -m site_assessment.cli tools/benchmark/site/example.npz --pixel 235 114 --footprint-radius-m 0.5 --surface-visible
```

The example is the first development gentle ramp. Its four numeric arrays are RGB, exposure heights, rectified calibration and optional metric depth. RGB values are rendered from view-independent texture evaluated at each ray's world hit. Camera motion is pure vertical translation with identical downward orientation. Reference depth is ideal ray-cast optical-axis distance, except explicit missing samples. A deterministic pixel supplied before estimation represents the user's selection in each trial. The classifier receives only that selection, the sensor inputs and the fixed acquisition protocol. Independent calibration, pose noise, specular surfaces, moving obstacles, real recordings, and physical suitability beyond exposed geometry require separate evidence.

The full result includes the mistaken-confirmation stress family. A separately named subtotal for the 13 other families describes exposed or data-degraded recordings under the acquisition assumption. It cannot replace the full-set headline.

Run `python tools/benchmark/site/check_ambiguity.py` for a supplemental observability check. Two supports beneath an identical opaque face differ by a 22 cm step through the selected footprint. Every camera ray first intersects the same face, and the script verifies identical RGB, calibration, heights and reference depth. Hidden-ground suitability therefore needs independent evidence even with ideal depth. This demonstration adds no benchmark trials.

A separate pose-control case uses a flat exposed development scene with aligned reference depth. Compare its nominal vertical acquisition to a repeat with a logged 0.20 m horizontal translation in the second view. For a planar target this produces a predictable horizontal image shift. The expected outcomes are suitable for the nominal depth measurement and unknown when the logged trajectory leaves the supported acquisition envelope. This control is excluded from the frozen headline, and represents measured camera displacement only.

Run `python tools/benchmark/site/check_pose.py` to repeat the pose control. The +0.20 m second-view shift uses a planar homography with newly exposed border pixels set to zero. The selected footprint is away from that border.

An exposed rigid slab with the same top shape and material is a third indistinguishable world. Geometry is suitable on the exposed slab and indeterminate beneath the cover. The script verifies that with the same affirmative exposure declaration, both receive the identical suitable depth verdict, while withholding confirmation yields unknown. This is an identifiability example, and imposes no numerical upper bound on the differently sampled benchmark.
