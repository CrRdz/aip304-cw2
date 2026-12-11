# Submission handoff

Ready: executed standalone notebook, five-page LaTeX PDF report, editable LaTeX/BibTeX source ZIP, reproduction assets with all four model checkpoints.

## Run the notebook with the saved checkpoints

Download aip304-cw2.ipynb and reproduction-assets.zip. Keep the ZIP intact.

- Local Jupyter: place both files in the same folder and open the notebook there. Select Run All.
- Google Colab: open the notebook, then use Files → Upload to put reproduction-assets.zip in /content/. Select Runtime → Run all.

The defaults (MODE = 'full', RUN_SOURCE = 'auto') read the ZIP, verify the four A800 checkpoints, recompute test metrics and run live inference. Previously extracted assets also work. The notebook downloads the public PlantSeg images on first use and reads the checkpoint assets locally, without a GitHub login.

If the ZIP and unpacked checkpoints are both absent, full mode trains four CNNs. Set RUN_SOURCE = 'train' to train with the assets present, or MODE = 'demo' for a one-epoch training demonstration.

To edit the report, unzip aip304-cw2-latex.zip and open main.tex (identity fields are near the start; contributions near the end). Upload the complete ZIP to Overleaf for pdfLaTeX compilation, or run pdflatex main, bibtex main, pdflatex main twice locally. Generated measured values are in generated/results.tex; regenerate them from the notebook rather than editing numbers by hand. From the full repository, python scripts/build_report.py rebuilds the PDF without retraining.

Required before final submission:
1. Fill student name(s), ID(s) and actual contributions in the notebook/report source and regenerate the report.
2. Record a <=3-minute video with every member's face visible during narration, working inference, a measured result and a limitation. Follow the included video script.
3. Upload the notebook, report and real video together. Include reproduction-assets.zip if using its checkpoints for rapid reproduction. No course-platform upload has been made.

## Optional command-line inference

To run the standalone prediction script, unzip reproduction-assets.zip, enter the extracted aip304-cw2/ folder and install requirements.txt. Then run:

    python scripts/predict.py --checkpoint artifacts/checkpoints/full/SELECTED.pt --image YOUR_IMAGE.jpg

Replace SELECTED with selected_model from artifacts/results/full/selection.json. This loads the exact checkpoint and accepts only RGB pixels. No dataset download is needed for a user-supplied image.

Do not submit this package without the video: the task sheet treats an incomplete submission as zero marks.
