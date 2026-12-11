# Submitting to the leaderboard

The leaderboard is [LEADERBOARD.md](../LEADERBOARD.md), generated from the folders in [submissions/](submissions).
An entry is a pull request that adds one folder. CI validates it, recomputes every number from the submitted episodes
and replays a few of them; a maintainer merges it.

## 1. Run on the frozen chips

Evaluate your model on all 100 frozen chips of a tier with the standard settings:

```bash
python scripts/evaluate.py --policy model --model <model> --base-url <endpoint> --tier 2q1c --n 100 --out results/my-model
```

Keep discovery on and the tier's turn cap; do not edit the environment. A strategy prompt (`--prompt-addendum`)
puts the entry in the **guided** track, and its sha256 goes in `meta.json`. Without one, the entry is in the **raw**
track. Report the sampling settings you used (temperature, thinking budget, vision or `--text-only`).

## 2. Build the submission folder

```bash
python scripts/leaderboard.py new --from results/my-model --kind model --model <model> --name "My model" \
    --track raw --submitter "My lab" --settings '{"temperature": 0.7, "thinking_tokens": 4096, "visual": true}' \
    --out leaderboard/submissions/2026-11-01-my-model
```

This writes `meta.json`, `episodes.jsonl` (the evaluation rows) and `actions.jsonl` (every episode's actions, from
the transcripts under `results/my-model/episodes/`). Transcripts with the model's reasoning are welcome but not
required: link them in `meta.json` (`link`). `meta.json` declares the tergite-chipcal version you have installed,
the release the check on your pull request installs to replay the entry; `--chipcal-version` states another.

## 3. Check it and open a pull request

```bash
python scripts/leaderboard.py validate
python scripts/leaderboard.py verify leaderboard/submissions/2026-11-01-my-model --chips 2
python scripts/leaderboard.py render
```

`render` rewrites `LEADERBOARD.md` and the chart at the top of the main README (`docs/leaderboard-2q1c-*.svg`).
Commit the folder and the regenerated files, and open a pull request.

## How entries are checked

- Every number on the board is recomputed from `episodes.jsonl`; a summary you write yourself is not used.
- The simulator is deterministic given a chip and an action sequence. `verify` replays the submitted actions of
  chips chosen from the folder name and checks that they reach the recorded scores, so a score cannot be edited
  without an action sequence that earns it. CI replays 2 chips; maintainers may replay all of them before merging.
- A code baseline (`--kind code`) is checked by rerunning its policy on those chips.
- An entry of the code interface is checked by replaying its stored requests (below). The code the model wrote is
  not part of the entry and is never run.
- Entries on fewer than all frozen chips are listed as partial and not ranked.

Rules: use only what the environment shows the agent (no hidden device parameters, no oracle), the frozen chips of
the stated benchmark version, and the standard environment settings.

## Entries of the code interface

A model run on the code interface ([docs/schedule-protocol.md](../docs/schedule-protocol.md), tier 2q1c) is
evaluated and packed the same way, with `--interface schedule` on both commands:

```bash
python scripts/evaluate.py --policy model --interface schedule --model <model> --base-url <endpoint> --tier 2q1c --n 100 --out results/my-model-code
python scripts/leaderboard.py new --from results/my-model-code --kind model --interface schedule --model <model> --name "My model" \
    --track raw --submitter "My lab" --settings '{"temperature": 0.7, "thinking_tokens": 4096}' \
    --out leaderboard/submissions/2026-12-01-my-model-code
```

The folder holds `requests.jsonl.gz` in place of `actions.jsonl`: for every episode, turn by turn, the requests the
environment executed (the event list of each schedule, each commit, benchmark and stop). `verify` replays those
requests on the chips and compares the scores. It starts no sandbox and runs no submitted code, so an entry
cannot ask the verifier to execute anything. The same rules apply: only what the environment shows the agent, the
frozen chips, the standard settings (the tier's reply cap, the standard sandbox limits).

A request log is about a megabyte per episode, compressed. The repository keeps logs up to 5 MB, a few chips. A
larger one is published with the run in the [dataset of runs](https://huggingface.co/datasets/tergite/tergite-chipcal-runs),
and the entry holds `requests.json` in its place: the log's address there, its size and its SHA-256.
`python scripts/leaderboard.py detach leaderboard/submissions/<folder>` makes the swap. `validate` then checks the
pointer and needs no network; `verify` takes the log from this machine or downloads it, and replays no file whose
hash differs. To submit such an entry from outside, open the pull request with the pointer and send the
maintainers the log; they publish it with the run.

The code interface has two levels of guidance (`--guidance` of `scripts/evaluate.py`): `full`, the default, gives the
model reference material in its sandbox (the scheduler's documentation, the public source of a calibration suite,
worked examples) and the guidance sections of the prompt; `none` is the bare interface. An entry is run at one
level; `new` takes it from the episodes and writes it to `meta.json`.

Entries of the code interface have a board of their own: a section "code interface" per tier in
[LEADERBOARD.md](../LEADERBOARD.md) and a chart of their own (`docs/leaderboard-2q1c-code-*.svg`). The chips and the
score are those of the other entries; the task is not, so the two kinds of entry are not ranked together. The
board shows each entry's level of guidance and, per reply, how often its code failed, held no code or was refused
a request by the lab.

## For maintainers: publishing a model entry

Every model entry on the board has its full run on Hugging Face in
[tergite/tergite-chipcal-runs](https://huggingface.co/datasets/tergite/tergite-chipcal-runs): transcripts, the plots
the model saw and the simulated data of every measurement. Publish both together:

1. Set the entry's `meta.json` `link` to `https://huggingface.co/datasets/tergite/tergite-chipcal-runs/tree/main/<tier>/<folder>`.
2. Add the run, replay it to save its measurements (and re-confirm every score), and rewrite the dataset card.
   A run of the code interface is added the same way: its episodes carry the transcript, the request log, the
   lab's replies, the values of every run and `session.py`, the code the model wrote; its `measure` replays the
   request log, and is needed only to confirm the scores or for a run made with `--no-save-measurements`:

   ```bash
   python scripts/export_runs.py add leaderboard/submissions/<folder> --results results/<run>
   python scripts/export_runs.py measure leaderboard/submissions/<folder>     # or --index i per episode, in parallel
   python scripts/leaderboard.py detach leaderboard/submissions/<folder>      # code interface, request log above 5 MB
   python scripts/export_runs.py card
   python scripts/export_runs.py check      # every model entry on the board has its run, and the request log it names
   ```

3. `python scripts/leaderboard.py render`, commit, merge, then upload:
   `hf upload tergite/tergite-chipcal-runs build/hf-runs . --repo-type dataset`.
