# NeurOS

**NeurOS (neural operating system)** is a software layer between EEG headsets and applications. The goal is to decode a user's intent on different headsets **without a calibration session for each new user**.

**Status:** v1, a research prototype (September to November 2026). It covers a data layer over 12 public EEG datasets, an evaluation harness, and a live engine that turns EEG into left/right commands.

## What we found

Two-class (left vs right hand) motor imagery, tested on people the model never trained on. These are offline development numbers; the locked test set has not been used for any of them.

| Question | Result |
|---|---|
| Does the standard no-calibration benchmark measure imagined movement? (BNCI2014-001, 9 people) | Mostly not. EEGNet with Euclidean alignment scores 75.0%, but the on-screen cue period alone scores 75.8%. Once the arrow is gone, accuracy is **60.6%** |
| Does pooling datasets help? (339 people, 7 datasets, 3 seeds) | A little: **+1.3 points** over one model per dataset (p = 1e-5) |
| Does it carry over to a dataset it never saw? | Yes: 66.3%, against 66.4% when that dataset is in training |
| How well does it work after 2 minutes of unlabelled use? (73 people, 3 cue-free datasets) | 56.8% to 66.0% by dataset; 10 of 73 people reach 70% |
| How much calibration can it save? (50 people, 2 datasets) | About 3 minutes comes within 0.7 and 2.5 points of a conventional 10 to 13 minute session |
| Does the live engine hold up on replayed sessions? (34 people) | 61.4% of its commands are right; p99 latency 1.6 ms |
| Can three electrodes (C3, Cz, C4) do the job? | Not yet: 55.7%, 3.4 points below the full cap |
| Does it stay quiet when the user is resting? | **No:** it issues a command on 24.7% of decisions at rest, against 20.4% during imagined movement |

**What didn't raise accuracy:** more training windows and extra movement classes (+0.3 to +0.4 points), aligning each person's rhythm frequency (-0.24), and fine-tuning a pretrained motor-imagery model (+0.9, not significant). The limit looks like the signal each person produces more than the model.

## What's in the repo

| Where | What |
|---|---|
| [`src/neuros/`](src/neuros/__init__.py) | The Python package: the data layer (registry, harmonisation, validation, montage, vocabulary, splits), the causal signal chain (`signal/`), Euclidean Alignment (`align/`), the EEGNet encoder (`models/`) and its trainer (`train/`), experiments (`eval/`), and the **live engine** (`engine/`: sources, quality gate, online alignment, policy, model bundle, WebSocket server, simulator) with its Python client (`client.py`) |
| [`clients/js/`](clients/js/) | The JavaScript SDK (`neuros-client.js`) and the live demo page (`demo.html`, served by the engine) |
| [`configs/`](configs/) | The data config (the signed-off signal contract), one YAML per experiment (`e0.yaml`, ...) and the **locked test set** |
| [`tests/`](tests/) | Unit and property tests on synthetic EEG; `data`-marked tests run against downloaded datasets |

## Developer quickstart

Needs Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/) (`python -m pip install uv`).

```bash
uv sync --extra dev --extra ml            # create .venv from the lockfile (ml = PyTorch, CPU)
uv run pytest                             # unit + property tests (no network)
uv run neuros datasets --check            # registry, cross-checked with MOABB's metadata
uv run neuros montage                     # C-core (26 channels) and headset coverage
uv run neuros split                       # verify the locked test set
uv run neuros --config configs/data.yaml download --dataset BNCI2014_001
uv run neuros --config configs/data.yaml validate --dataset BNCI2014_001
uv run neuros filters                     # the causal filter's delay and gains at every native rate
uv run neuros --config configs/data.yaml baseline --dataset BNCI2014_001   # Riemannian baselines
uv run neuros --config configs/data.yaml loso --experiment configs/e0.yaml  # E0: EEGNet, LOSO
```

- Raw data goes to `data/raw/` with a SHA-256 manifest in `data/manifests/`; reports go to `results/`. All three folders are git-ignored. Set `NEUROS_DATA_DIR` to put the data elsewhere (e.g. on the cluster).
- Run the downloaded-data tests with `NEUROS_DATA_TESTS=1 uv run pytest -m data`.
- `neuros loso` trains one fold per person in parallel processes (default: CPUs ÷ 2 workers × 2 threads). E0 takes about 50 minutes per alignment on the dev laptop. Add `--max-epochs 2 --subjects 1 2 3` for a quick smoke test.
- Offline windows start after the class has left the screen. `neuros datasets` shows each dataset's window and flags the ones where the class stays on screen; `baseline --window START END` fixes a window for diagnostics such as the cue-only control (`--window 0 0.5`).
- Optional: `uv run pre-commit install` runs format, lint and types before each commit.

## The live engine (headset → intents)

Needs the engine extra: `uv sync --inexact --extra engine` (pylsl, websockets, brainflow; `--inexact` keeps the dev/ml packages).

```bash
# 1. A model bundle: the shipping model + what the engine needs (GPU recommended)
uv run neuros --config configs/data.yaml bundle --experiment configs/e2.yaml --out bundles/mvp-v0 --device cuda

# 2a. Rehearse with a virtual headset: a dataset person the bundle never trained on, in real time
uv run neuros --config configs/data.yaml simulate --bundle bundles/mvp-v0 \
    --dataset GuttmannFlury2025 --subject 3 --speed 1 --serve --wait-for-app
#     then open http://127.0.0.1:8765/ (the demo page)

# 2b. The real headset (OpenBCI Ganglion over BrainFlow; channels named by its profile)
uv run neuros --config configs/data.yaml run --bundle bundles/mvp-v0 \
    --brainflow GANGLION_BOARD --serial-port COM3 --headset ganglion
#     or any LSL EEG stream: --lsl [NAME]
```

Apps receive `neuros.intent.v0` events on `ws://127.0.0.1:8765`; the engine binds to this machine only.

```js
import { NeurOSClient } from "./clients/js/neuros-client.js";
new NeurOSClient("ws://127.0.0.1:8765").on("intent", (e) => console.log(e.command)).connect();
```

```python
from neuros.client import intents
async for event in intents():            # inside an async function
    print(event["type"], event.get("command"))
```

- **Quick calibration (optional):** the demo page's button (or `client.calibrate()`) starts about 3 minutes of guided trials (10 per hand). The engine then fine-tunes a copy of the model to the person, which takes about a second, and switches to it; intents then carry `calibration.level: "quick"`. With too few usable trials it says so and stays on zero calibration. On a replay it uses the recording's own trials; `neuros simulate --calibrate` scores both arms.
- Decisions arrive 8 times a second. `HOLD` comes with a reason (`warmup`, `low_confidence`, `unrecognized`, `flat`, `saturated`, `motion`, `signal_gap`); the engine never guesses.
- `neuros simulate` refuses locked-test people, and people who trained the bundle (their accuracy would be inflated) unless `--allow-seen`. `--out FILE` writes the replay's score against the ground truth.
- `neuros simulate --lsl-out NAME` publishes a session as an LSL stream for rehearsing `neuros run --lsl NAME`. LSL opens network sockets (Windows may ask for firewall permission); the LSL test runs only with `NEUROS_LSL_TESTS=1`.

## House rules for code

*"clean, heavily commented, production-grade, and include thorough error handling and data boundary checks."* In practice:

1. **Train–serve parity:** one causal preprocessing implementation for training and live data.
2. **Person-level isolation:** splits by person; locked test people never touch training or tuning.
3. **Typed, validated boundaries:** every array carries its metadata; failures raise typed `NeurOS*Error`s with context.
4. **Fail safe, never silent:** the live engine turns any invalid input into `HOLD` with a reason code.
5. **Reproducible numbers:** results carry git SHA, config hash, data hash and seed.

Code comments cite section numbers (§), decision numbers (`D-0xx`) and `knowledge-base/` paths. These refer to design notes kept outside this repo.
