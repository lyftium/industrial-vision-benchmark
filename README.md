# Industrial vision benchmark · Solar cell inspection

[Explore the inspection threshold](https://lyftium.github.io/#inspection) · [Training code](bench.py) · [Counts and raw timings](results.json)

Can a classifier calibrated on monocrystalline cells still catch 90% of defects on polycrystalline cells? I tested two image sizes with the same frozen MobileNetV3 Small encoder and a separate linear classifier for each size.

**At 224 pixels, the classifier caught 95.5% of defects but flagged 89% of all cells for review.** I would keep manual review in place. The smaller input reduced the workload, but missed 170 defects.

| Input | Cutoff | Recall | Precision | Average precision | Missed / 402 | False alarms / 920 | Encoder p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 × 96 | 0.56 | 57.7% | 58.7% | 0.618 | 170 | 163 | 42.5 / 50.0 ms |
| 224 × 224 | 0.43 | 95.5% | 32.6% | 0.679 | 18 | 793 | 52.9 / 59.3 ms |

Both settings caught 57 of 63 validation defects. At 224 pixels, the fraction of healthy cells flagged went from 6/118 in validation to 793/920 on the new material. The larger model input recovered 152 more defects in total than the smaller one while adding 630 false alarms. These results compare two separately calibrated pipelines. They do not isolate resolution as the sole cause.

## Protocol

1. Check every decoded grayscale image for exact duplicates with SHA-256. Exclude 401 fractional labels to study the two endpoints. The remaining 2,223 cells include 901 monocrystalline and 1,322 polycrystalline examples.
2. Split the 901 monocrystalline cells into 720 training and 181 validation examples, stratified by label with seed 42. Resize the entire cell, repeat grayscale into RGB and apply ImageNet normalization. Fit a standardizer and class-balanced logistic regression (C = 1) on training embeddings only.
3. Pick the highest cutoff on a 0.01 grid that catches at least 90% of validation positives. Freeze each cutoff before evaluating on all 1,322 polycrystalline cells. Each curve entry at index i records true and false positives at score ≥ i/100. Changing the slider after seeing the test results is exploratory.
4. Time only the encoder on one preprocessed tensor per size on Apple M1 Pro CPU, three Torch threads. Alternate order, discard 20 warmups per size and keep 200 samples each. Image decoding, resizing and the classifier are excluded. Times vary by machine.

The split tests transfer across materials. Module IDs are absent from the label file, so the validation split may share modules with training. Similar cells may remain correlated. Excluding ambiguous labels limits what this says about real inspections. A next test should reserve entire modules and include uncertain cases for human review.

## Reproduce with Python 3.11

Run from the repository root. The first run downloads torchvision ImageNet weights. The last command checks aggregate counts and timing records using only the standard library.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/zae-bayern/elpv-dataset.git elpv
git -C elpv checkout 9fbc5dab1232d19c65aa2d541eefd08b7683157d
python bench.py elpv/src/elpv_dataset/data
python check.py
```

Images belong to the [ELPV dataset by Deitsch et al.](https://github.com/zae-bayern/elpv-dataset) and carry a [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/). This study publishes aggregate results and code only. Contact the dataset authors for commercial use.
