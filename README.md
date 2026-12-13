# When do small transformers learn the rules of chess?

Code and report for DL Fall 2026, Project 3. We train small transformers (5 to 19 million
parameters) to predict the next move in human chess games from Lichess. Each training run
saves 115 checkpoints, and we score every checkpoint on 14 chess skills, from writing a
well-formed move to knowing when castling is still allowed. The report is
[`report/report.pdf`](report/report.pdf).

## Main results

Over 61 training runs (key numbers in `results/summary.md`):

* Every run learns all 14 skills. Most skills appear at nearly the same step in every seed
  (within a factor of 1.25). Skills that depend on earlier moves vary by up to a factor of
  8, through both the initial weights and the order of the games.
* The skills are learned in almost the same order in every run. How often a rule comes up
  in games predicts the order; how far back the model has to look does not. Showing the
  two rarest history rules (en passant and castling denial) ten times as often halves the
  steps needed to learn them.
* Piece location is learned when one attention head starts to look up where pieces of the
  type being moved last arrived. Resetting the top eight heads to their earlier attention
  removes 67% of the skill, and biasing one head per layer toward this pattern halves the
  time needed to learn it.
* The sudden jumps in the check, mate and promotion flags come mostly from scoring only the
  model's top prediction.

## What is in the repository

| Path | Contents |
|---|---|
| `run_experiments.ipynb` | Notebook that reproduces the results and lets you play against a model |
| `chessem/` | The Python package (see below) |
| `scripts/` | Command-line steps: data download and preparation, suite building, head patching, attention maps, tables and figures |
| `configs/` | Model sizes (`S.yaml`, `M.yaml`, `L.yaml`) and `runs.txt`, the settings of all 61 runs |
| `runs/` | What each run saved: skill scores, losses, attention scores and probe results (no weights) |
| `models/` | Final weights of three runs: `S_s0`, `M_s0` and `L_s0` |
| `results/` | Tables (CSV) and figures computed from `runs/` |
| `report/` | The report, as PDF and LaTeX |

| Module | What it does |
|---|---|
| `chessem/tokenizer.py` | Encodes each move as four tokens: piece, from-square, to-square and a flag |
| `chessem/lichess.py` | Downloads, filters and tokenizes Lichess games |
| `chessem/model.py` | The transformer, with tools to read and override attention |
| `chessem/data.py` | Packs games into training rows |
| `chessem/train.py` | Training loop and checkpoint schedule |
| `chessem/skills.py` | Builds the skill suite and the probe positions from test games |
| `chessem/evaluate.py` | Scores every checkpoint of a run on the skill suite |
| `chessem/emergence.py` | Emergence step, width of the rise, seed statistics |
| `chessem/heads.py` | Attention-pattern scores and head patching |
| `chessem/probes.py` | Linear probes on the residual stream |
| `chessem/synthetic.py` | Random legal games, for pre-pretraining |
| `chessem/chess960.py` | Chess960 test games and suite |
| `chessem/play.py` | Move probabilities and games against a model |

## Setup

Python 3.12 and PyTorch 2.7.1:

```bash
git clone https://github.com/Idriss-Malek/chess-emergence.git
cd chess-emergence
python -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The first `pip` line installs the CUDA 12.6 build used for the report; for a CPU or a Mac,
take the install line from https://pytorch.org instead. Downloading the data also needs
`curl` and `zstd`.

## Running the notebook

Start Jupyter from the repository root and run the cells in order. On Google Colab, pick a
GPU runtime; the first cell clones this repository and installs what is missing.

The notebook has three parts:

1. The report's results, recomputed from `runs/`. This needs no GPU and takes about a
   minute.
2. The whole pipeline at a smaller scale: data, training, and every analysis of the report.
3. Playing with a model.

`MODE` sets the scale of part 2:

| `MODE` | Data | One training run | Use it to |
|---|---|---|---|
| `smoke` | 8k games | 60 steps of 4 rows | check that every cell runs (minutes, a CPU is enough) |
| `quick` | about 120k games | 1,200 steps of 32 rows | see the main effects on one GPU |
| `full` | 3.7M games | 15,260 steps of 64 rows | rerun the report's settings (hours per run on a large GPU) |

The outputs saved in the notebook come from `MODE = "quick"` and `RUNS = ["S_s0"]`, so
parts 2 and 3 show a small model trained in the notebook, and their numbers differ from
the report's. To play with a model from the report, set
`CKPT = "models/S_s0_step015260.pt"` in part 3.

## Reproducing the report from the command line

This needs a GPU with a lot of memory. Training the 61 runs took about 50 GPU-hours.

Data: about 3.7M games from the first 6 GB of the January 2022 Lichess dump, the skill
suite, random games for pre-pretraining, rule counts for upsampling, and Chess960 games.

```bash
bash scripts/download_lichess.sh 2022-01 data/raw/lichess_2022-01.part.pgn.zst
python scripts/prepare_data.py --source data/raw/lichess_2022-01.part.pgn.zst --target-games 3900000 --workers 32
python scripts/build_suite.py --n-games 20000 --workers 32
python -m chessem.synthetic --out data/synthetic/train --tokens 50000000
python scripts/rule_flags.py --split data/lichess/train
curl -sL -o data/raw/chess960_2022-01.part.pgn.zst \
    https://database.lichess.org/chess960/lichess_db_chess960_rated_2022-01.pgn.zst
python -m chessem.chess960 --source data/raw/chess960_2022-01.part.pgn.zst --n-games 4000
```

One run (`S_s0`: model S, seed 0) and its analyses:

```bash
python -m chessem.train --config configs/S.yaml --name S_s0 --init-seed 0 --data-seed 0
python -m chessem.evaluate --run runs/S_s0                         # skill suite, every checkpoint
python -m chessem.evaluate --run runs/S_s0 --suite data/suite960 --test data/chess960/test --tag 960 --every 8
python -m chessem.probes --run runs/S_s0                           # linear probes
python -m chessem.heads taxonomy --run runs/S_s0                   # attention patterns
python scripts/run_patching.py --runs S_s0                         # forward head patching
python scripts/run_patching.py --runs S_s0 --reverse               # reverse head patching
python scripts/progress_measures.py --runs S_s0                    # weight norms
```

Each line of `configs/runs.txt` is one run: its name, model size, initialization seed,
data-order seed and extra training options. The line `S_orc3_s0  S  0  0  --oracle_bias 3.0`,
for example, is trained with

```bash
python -m chessem.train --config configs/S.yaml --name S_orc3_s0 --init-seed 0 --data-seed 0 --oracle_bias 3.0
```

The tables and figures:

```bash
python scripts/skill_stats.py           # how often each skill comes up in human games, and its lookback
python scripts/analyze.py               # every table and figure in results/
python scripts/summarize_results.py     # results/summary.md
python report/make_tables.py            # LaTeX tables of the report
```

`analyze.py` and `summarize_results.py` read only the files in `runs/`, so they work
without the model weights.

## Details

### Data

* Lichess standard rated games from January 2022 (https://database.lichess.org, CC0).
* We keep rated blitz and rapid games with both players rated 800 to 3000, at least 10
  plies, and not abandoned. No 200-point band of average rating may hold more than 12% of
  the games.
* 18.4M games read and 3.72M kept, split by a hash of the game id: 3,636,050 for training
  (998M tokens), 10,982 for validation and 22,046 for testing. Games longer than 255 plies
  are cut to fit the 1,024-token context.
* Each ply is four tokens: piece type, from-square, to-square, and a flag for the move type
  (normal, castling, en passant, four promotions) combined with check or mate. With padding
  and a start token the vocabulary has 93 tokens.
* The skill suite comes from 20,000 test games and the probe positions from 4,000 of them.

### Models and training

| Model | Layers | Width | Heads | Parameters (without embeddings) |
|---|---|---|---|---|
| S | 6 | 256 | 2 | 4.75M |
| M | 6 | 384 | 4 | 10.6M |
| L | 6 | 512 | 4 | 18.8M |

The models are Qwen3-style decoders (RMSNorm, rotary embeddings, QK-norm, SwiGLU). Every
run trains for 15,260 steps of 64 rows of 1,024 tokens, which is 1B tokens or about one
pass over the data. We use AdamW (betas 0.9 and 0.95, weight decay 0.1), a peak learning
rate of 1e-3 after 200 warmup steps, cosine decay to 10% of the peak, gradient clipping at
1.0 and bf16. The initialization seed and the data-order seed are set separately.
Checkpoints are saved at steps 0, 1, 2, 3, 4, 6, 8, 11 and 16, then every 8 steps up to
200, every 25 up to 1,000, every 100 up to 3,000, every 250 up to 6,000 and every 500 after
that (115 in all).

### The 61 runs

| Group | Runs |
|---|---|
| Models S, M, L | 10, 5 and 3 seeds |
| Seed decomposition | initialization seed and data-order seed changed one at a time (4 runs) |
| Number of heads | 1, 4, 8 and 16 heads at width 256, 2 seeds each |
| Depth | 2, 4 and 8 layers, 2 seeds each |
| Oracle attention bias | bias 1 and 3 toward piece-history tokens, 3 seeds each |
| Rare rules upsampled | games with an en passant capture or a castling-denial position shown 10 times as often, 3 seeds |
| Pre-pretraining | 50M tokens of random legal games, then human games (same total), 3 seeds |
| Dense checkpoints | model S rerun with a checkpoint every 2 steps up to step 400 |
| Training settings | learning rate 3e-4 and 3e-3, no weight decay, batches of 16 and 256 rows (same tokens), games with an average rating below 1500 or of 2000 and above |

### The 14 skills

| Skill | Correct when |
|---|---|
| Syntax | the predicted token has the right type for its slot |
| Piece choice | the side to move has a legal move with the predicted piece type |
| Piece location | the predicted square holds a piece of the given type |
| Short-range and sliding destination | the destination is legal (knight, king, pawn; bishop, rook, queen) |
| Check flag, mate flag, promotion | the flag has the right check, mate or promotion status |
| Evading check | the generated move is legal while in check |
| Respecting pins | a pinned piece stays on the pin line |
| Castling allowed and denied | the model castles when it may, and not after the king stepped out and back (same board) |
| En passant | the model captures en passant right after the two-square move, and not four plies later (same board) |
| Full legal move | the move the model writes token by token is legal |

## Acknowledgments

Uses PyTorch, python-chess and Lichess open data (CC0).

An LLM coding assistant helped write the code, run the experiments, make the figures and
tables, organize the repository and edit the text.
