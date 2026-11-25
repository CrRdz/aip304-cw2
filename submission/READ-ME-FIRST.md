# Submission handoff

Ready: executed standalone notebook, five-page LaTeX PDF report, editable LaTeX/BibTeX source ZIP, reproduction assets with all four model checkpoints.

To edit the report, unzip aip304-cw2-latex.zip and open main.tex (identity fields are near the start; contributions near the end). Upload the complete ZIP to Overleaf for pdfLaTeX compilation, or run pdflatex main, bibtex main, pdflatex main twice locally. Generated measured values are in generated/results.tex; regenerate them from the notebook rather than editing numbers by hand. From the full repository, python scripts/build_report.py rebuilds the PDF without retraining.

Required before final submission:
1. Fill student name(s), ID(s) and actual contributions in the notebook/report source and regenerate the report.
2. Record a <=3-minute video with every member's face visible during narration, working inference, a measured result and a limitation. Follow the included video script.
3. Upload the notebook, report and real video together. Include reproduction-assets.zip if using its checkpoints for rapid reproduction. No course-platform upload has been made.

To use checkpoint assets, unzip reproduction-assets.zip in the working directory. It creates aip304-cw2/ with src/, scripts/, data/manifests/ and artifacts/. No private GitHub access is needed. From that folder install requirements.txt, then run:

    python scripts/predict.py --checkpoint artifacts/checkpoints/full/SELECTED.pt --image YOUR_IMAGE.jpg

Replace SELECTED with selected_model from artifacts/results/full/selection.json. This loads the exact checkpoint and accepts only RGB pixels. No dataset download is needed for a user-supplied image.

The full notebook can train from scratch without assets. Cached training reuse requires the recorded implementation and library versions to match, including PyTorch build identifiers; on a different CUDA build, keep the supplied assets separately and perform full reproduction in a clean directory, or use predict.py for inference-only loading.

Do not submit this package without the video: the task sheet treats an incomplete submission as zero marks.
