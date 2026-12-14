# Group 75 · Recording script and slide cues

The following script was prepared for the Option 1 recording. The [timed subtitles](../reports/Group_75.srt) follow the recorded narration. The local video is `submission/Group_75.mp4`.

- Chenrui Zhu opens the presentation and explains the results. Yize Zheng covers the setup and limitations. Qi Chen demonstrates inference.
- Run `python scripts/build_presentation.py` from the repository root to generate `reports/aip304-cw2-slides.pptx` with six slides and presenter notes.
- The live example appears in the last code cell of [Group_75.ipynb](../submission/Group_75.ipynb). The audit excluded exact matches across partitions. The [sensitivity analysis](../figures/full/sensitivity_audit.csv) separately measures the effect of potential near-duplicates.

## Spoken Script (364 Words · ~2m26s Speaking + ~10–15s Live Inference = ~2m40s)

### 0:00–0:24 · Speaker A (Chenrui) · Slide 1 — Opening & Problem (~61 words)
*Screen: Slide 1 (Title, team IDs, Fig. 1 dataset overview & challenge cards).*

> Hi everyone—we’re Chenrui Zhu, Yize Zheng, and Qi Chen, presenting AIP304 Coursework Two, Option One. Our goal is to recognise both the plant host and its disease from a single field RGB photo. On PlantSeg v7’s nine-host, 43-class subset, that means tackling cluttered backgrounds, tiny lesions, and an 11.8-to-1 class imbalance. Over to Yize for our setup.

---

### 0:24–0:52 · Speaker B (Yize) · Slide 2 — Data Audit & Fair Experimental Design (~71 words)
*Screen: Slide 2 (4-step pipeline + 5-configuration controlled matrix).*

> Thanks, Chenrui. First, a pixel-hash audit gave us 4,219 clean images on the official splits with zero leakage. Using ImageNet ResNet-18, we compared a majority rule and frozen features against three single-factor changes: unfreezing stage 4, adding class weights, and adding mild flips and colour jitter—all under the same 8-epoch budget. Validation macro-F1 picked our winning model before we touched test data. Now Qi will demo it live.

---

### 0:52–1:32 · Speaker C (Qi) · Slide 3 → Live Notebook — Working Inference (~75 words + ~8–10s run)
*Screen: Flash Slide 3 (2 sec) → switch to Jupyter Notebook (`Try the selected model on one image`) and click **Run** while speaking.*

> Thanks, Yize. I’m running our winning checkpoint—fine-tuned with augmentation—live on a test photo. It only sees raw RGB pixels—no filename, host tag, or mask—resized full-frame so edge lesions stay intact.

*(Pause briefly while the apple photo and Top-5 table appear; point to `Recorded label` and row 0. Read the actual displayed prediction and score if using a custom image.)*

> And there it is: the top prediction is **apple black rot**, matching the recorded label, with a softmax score of **0.71**—well ahead of the runner-up at **0.27**. So how does it hold up across all 853 test images? Back to Chenrui.

---

### 1:32–2:06 · Speaker A (Chenrui) · Slide 4 → Slide 5 — Main Results & Why Augmentation Won (~86 words)
*Screen: Slide 4 (KPI cards, A800 results table, Fig. 2 learning curves).*

> On all 853 test images, unfreezing stage 4 gave the biggest leap—up **10 points** in macro-F1 over frozen features, weighting all 43 classes equally. Adding mild augmentation raised test macro-F1 another **4.36 points** to **69.04%**, with **73.51% accuracy**.

*Click to Slide 5 (Insight cards, Fig. 3 quartile strata & host accuracy, sensitivity strip).*

> Why did augmentation beat class weighting? Stage 4 quickly memorises training data, washing out class weights (**-1 point** on the 11 rarest classes), whereas augmentation regularises overfitting and gains **+8.7 points** on those exact rare classes—with identical rankings after near-duplicate checks. Over to Yize.

---

### 2:06–2:34 · Speaker B (Yize) · Slide 6 — Error Analysis, Limitations & Close (~71 words)
*Screen: Slide 6 (Fig. 5 prediction gallery & calibration raincloud + 3 limitation/next-step cards).*

> Looking at errors, the model gets the plant host right **88.3%** of the time, so most mistakes are fine-grained diseases on the same crop. Two key limitations remain: **26.5%** of errors still score **0.80 or higher** in confidence, so closed-set predictions need calibration and open-set rejection; and our single-seed, 8-epoch budget left augmentation still climbing, calling for multi-seed longer runs. Everything regenerates from our notebook—thanks for watching!
