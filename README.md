# When Does Recoding an Auxiliary Label Accelerate Generalization?

Josef Sarfati Korich and Xingru Huang · Columbia University · COMS 4776, Group 20

[Read the paper](COMS4776_Final.pdf) · [LaTeX source](paper/main.tex) · [Overleaf ZIP](COMS4776_Final_Overleaf.zip) · [Analysis scripts](analysis)

We kept the multiplication problems and the target answer fixed, then changed the extra question the network had to answer during training. On the main 49-element field task, the Hadamard MLP reached 95% target test accuracy in a median of 10,250 updates with the recoded question and 23,250 with the original. The difference narrowed to 0.25 percentage points by 100,000 updates.

## Reproduce the paper

Use Linux with Git, Bash, GNU coreutils, tar and Python 3.12. Start in a fresh directory.

```bash
git clone https://github.com/JosefKorich/auxiliary-label-recoding.git
cd auxiliary-label-recoding
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 matplotlib==3.10.8
bash reproduce.sh
```

The script prints the temporary output directories. It uses saved records and checkpoints. No retraining is required.

- `bash reproduce.sh --quick` verifies the release hashes, checks the algebra, rebuilds Figure 13 and its data from [the first 40 runs](tie.zip), and compares 40 target test scores at update 500 and ten paired differences with the archived Table 9 data from [the second batch](tie_early.zip). Both ZIPs include protocols and separate training instructions.
- `bash reproduce.sh --verify-inputs` also extracts the main study, compares the [readable scripts](analysis) with the archived versions and verifies 613 inputs. Both short modes skip PyTorch checkpoint replay.
- `bash reproduce.sh` runs the full analysis, including Figures 1–12, 132 contrasts and 120 checkpoint evaluations. Only the mechanism checkpoints support direct forward replay.

## Files and credits

The [archive](archive) contains a ZIP split into 19 parts. The script joins these parts automatically. For manual inspection, run `cat archive/main.part-* > main.zip` and `python -m zipfile -e main.zip study`. Inside the extracted directory, the core implementation is in `v8/code` and the later training scripts are in `hand/reproduction/source`. Earlier README files refer to earlier paper versions. Use this page for the final release.

Arthur Campos Simoes contributed to the core implementation as an external contributor. The paper describes the authors' roles and the assistance used. The original code and third-party license notices are preserved in the archive, including `v8/code/LICENSE` and `v8/code/third_party/grokking_fda/LICENSE`.

To build the report, run `pdflatex main.tex` twice from the paper directory or import the Overleaf ZIP.
