# AI Rock Paper Scissors

University Computer Vision course project. The user plays Rock-Paper-Scissors against the computer by showing a hand gesture to a webcam. The gesture is classified by **our own CNN**, compared with a random computer move, and the result and scores are displayed.

## Objectives
- Capture webcam frames in real time (OpenCV).
- Extract the hand region from a fixed on-screen box (ROI).
- Classify the gesture (rock / paper / scissors) with a small CNN trained by us.
- Generate the computer move, decide win / lose / draw, show moves and scores.

## Technology stack
Only course-taught libraries, plus one addition:

| Library | Use | In course? |
|---|---|---|
| Python, OpenCV | webcam, ROI, drawing, display | yes |
| NumPy, Matplotlib | arrays, plots | yes |
| TensorFlow / Keras | CNN | yes |
| scikit-learn | train/validation split, precision/recall/F1, confusion matrix | **no (new)** |

`requirements.txt` exists and lists exactly the five libraries our code imports (`tensorflow==2.21.0`, `opencv-python>=4.9,<5`, `numpy`, `matplotlib`, `scikit-learn`). TensorFlow 2.21.0 has an official Windows build for Python 3.12 (checked on PyPI/TensorFlow docs); on native Windows it runs on the CPU only, which is enough for this small CNN. scikit-learn is still waiting for the team's approval (it is not in the course).

## Folder structure (current)
```
AI-Rock-Paper-Scissors/
├── README.md
├── PROJECT_STATUS.md
├── requirements.txt
├── data/
│   ├── raw/            public datasets and our own webcam training images (one folder per class)
│   ├── webcam_test/    webcam images from an unseen session/person; never used for training
│   └── processed/      prepared arrays (train/validation/tests .npz) and a preview image
├── models/             saved model (later phases)
├── results/            charts and reports
└── src/
    ├── config.py
    ├── dataset_discovery.py
    ├── preprocessing.py
    ├── collect_data.py
    ├── explore_dataset.py
    ├── prepare_data.py
    ├── model.py
    ├── train.py
    ├── evaluate.py
    ├── game_logic.py
    └── app.py
```

All planned modules now exist.

## Module responsibilities
| Module | Input | Output | Status |
|---|---|---|---|
| `config.py` | none | constants (classes, frame size, ROI box, 64×64, folders) | done |
| `dataset_discovery.py` | `data/raw/` | dataset folders by role (train / validation / test), or a message saying what is missing | tested |
| `preprocessing.py` | camera frame | `prepare_frame` → frame 640×480 mirrored; `get_roi` → 300×300 color ROI; `preprocess_roi` (uses `make_square`) → (64, 64, 1) float32 in [0, 1] | tested (synthetic frames, 3 camera resolutions): the live-game input is identical to the training input |
| `prepare_data.py` | detected (or configured) folders | `data/processed/{train,validation,public_test,webcam_test}.npz` (`X`, `y`) and `preview_train.png`; printed split table | run on 2,892 real dataset images (mirror copy, see Evaluation results) |
| `collect_data.py` | webcam, session name, optional `test` | PNG color ROI images per class in `data/raw/own_webcam/<session>/` or `data/webcam_test/<session>/` | tested with a simulated camera (folders, counts, PNG size); **real webcam not tested yet** |
| `explore_dataset.py` | folder with `rock/`, `paper/`, `scissors/` | printed report, class chart, sample grid in `results/` | run on synthetic images; not yet run on a real dataset |
| `model.py` | none | `build_cnn()` → compiled Keras model, input (64, 64, 1), output 3 probabilities | built with real TensorFlow 2.21; 645,827 parameters confirmed |
| `train.py` | `train.npz`, `validation.npz` | `models/rps_cnn.keras`, `results/training_curves.png`, printed summary + overfitting hint | run (10 epochs) on synthetic data with real TF 2.21; model saved and loaded again |
| `evaluate.py` | saved model + `.npz` sets | `results/evaluation_report.txt`, `results/confusion_matrix_<set>.png`, printed summary table | run on synthetic data with real TF; all metrics, report and confusion matrices produced |
| `game_logic.py` | two move names | `get_computer_move()`, `decide_winner()` → "win"/"lose"/"draw", `update_scores()` | all 9 move combinations tested; computer move spread tested (30,000 draws) |
| `app.py` | webcam, `models/rps_cnn.keras` | OpenCV window: ROI box, your move (with confidence), computer move, result, scores | tested with a simulated camera and the real saved CNN (SPACE, `r`, `q`, low-confidence round); **real webcam not tested yet** |

## Key rule: one ROI and one preprocessing
Data collection, training and live prediction all use the functions in `src/preprocessing.py`. Frame → resized to 640×480 and mirrored → fixed 300×300 box at (300, 90) → grayscale → 64×64 → divided by 255. Own images are saved as lossless color ROI PNGs, so training applies `preprocess_roi` to them exactly as the live game will. A test confirmed that a saved PNG gives exactly the same CNN input as the live ROI.

Public dataset images that are not square (e.g. 300×200) are made square by `make_square` (border pixels are repeated on the shorter side, nothing is cut off, the hand is not stretched). Webcam ROIs are already square and pass through unchanged. Whether this padding looks right on the real dataset must be checked in `preview_train.png`.

## Dataset
The project trains on the Kaggle dataset [sanikamal/rock-paper-scissors-dataset](https://www.kaggle.com/datasets/sanikamal/rock-paper-scissors-dataset). Download it and **extract** it into `data/raw/`:
```
data/raw/Rock-Paper-Scissors/
    train/        rock/ paper/ scissors/
    test/         rock/ paper/ scissors/
    validation/   loose unlabeled images (not used)
```
Extra nesting levels are fine. `python src/dataset_discovery.py` shows what was detected. It appears to be a copy of Laurence Moroney's dataset described below (check the license before redistributing). DrGFreeman is kept here for reference.

### Laurence Moroney "Rock Paper Scissors"
- Train 2,520 images (840 per class), test 372 images (124 per class); 300×300 RGB; posed on a white background.
- Source descriptions (Roboflow page quoting the author) state the images were generated with CGI techniques. Check this visually before judging how realistic they are.
- License: sources disagree (CC BY 4.0 on Roboflow, CC BY 2.0 on a third-party mirror). Check the original homepage (laurencemoroney.com) before using.
- Original naming of "test" and "validation" differs between mirrors; confirm which folder is which.

### DrGFreeman "Rock-Paper-Scissors" (Kaggle)
- 2,188 images: rock 726, paper 710, scissors 752 (author's README). A paper citing the same dataset reports different class counts, so count locally.
- 300×200 PNG, RGB, green background, relatively consistent lighting and white balance.
- License: CC-BY-SA 4.0 (ShareAlike applies if we redistribute data derived from it).
- Single author and setting, so limited variety.

### Our own webcam images
Collected later with the same ROI box used by the live app, with different people, backgrounds and lighting. Dataset choice is pending the local exploration results.

## Data splitting and leakage prevention
Implemented in `src/prepare_data.py`.
- Sets: **train**, **validation**, **public_test** (official test folder of the public dataset; if there is none, a stratified 15% of the public images, `TEST_FRACTION`), and **webcam_test** (our own images from an unseen session or person, never used for training or validation).
- Exact duplicates (same file content) are removed. Any training image identical to a test image is removed from training.
- Own images: whole sessions listed in `VALIDATION_SESSIONS` (in `config.py`) go to validation. The remaining images are split randomly (default 85% / 15%, same share per class, seed 42).
- A leakage check stops the script if one file appears in two sets.
- Limitation: near-duplicates (very similar but not identical images, e.g. consecutive frames) are not detected. This is why own data is saved one image per keypress, and why whole sessions should be held out for validation.

## CNN and training
`model.py` copies the professor's CNN notebook: Conv2D(32, 3×3) → MaxPool(2×2) → Conv2D(64, 3×3) → MaxPool(2×2) → Conv2D(64, 3×3) → Flatten → Dense(64) → Dense(3, softmax). Input 64×64×1 (notebook: 28×28×1), 3 outputs (notebook: 10). Adam optimizer, sparse categorical crossentropy, accuracy metric (as in the notebook).

Expected size by hand calculation: 645,827 parameters (most are in the first Dense layer, because the 64×64 input gives a larger Flatten than MNIST). Confirm this with `model.summary()` when training runs.

Training settings (in `config.py`): 10 epochs, batch size 32, seed 42. The final-epoch model is saved (no early stopping, which the course did not cover). No Dropout or data augmentation yet: they are added only if the training curves show overfitting.

## How to read the metrics
- **Training accuracy:** share of training images the model gets right. Shows if it learns at all.
- **Validation accuracy:** same, on images not used for learning. Shows if it generalizes.
- **Test accuracy:** same, on images never used during training or tuning. We have two kinds: `public_test` (if the dataset has an official test folder) and `webcam_test` (our unseen session/person), which is the most realistic.
- **Precision (per class):** when the model says "rock", how often it is really rock.
- **Recall (per class):** of all real rocks, how many the model found.
- **F1-score:** one number combining precision and recall (high only if both are high). Macro F1 = average over the 3 classes.
- **Confusion matrix:** table with real class in rows and predicted class in columns. Numbers outside the diagonal are mistakes, and show which gestures get mixed up.
- **Training and validation loss:** how wrong the model's probabilities are (lower is better). Plotted per epoch in `training_curves.png`.
- **Overfitting:** training results keep improving but validation results stop improving or get worse (a big gap). **Underfitting:** both stay poor. `train.py` prints a rule-of-thumb hint, but the curves decide.

## Evaluation results
Trained with the settings above on a **GitHub mirror** of the dataset (`mariya0900/rock-paper-scissors`; same folder counts, not checked byte for byte against the Kaggle download). Linux sandbox, CPU. Run it again on your Kaggle copy and report your own numbers.

| set | images (per class) | accuracy | macro precision | macro recall | macro F1 |
|---|---|---|---|---|---|
| train | 2,142 (714) | 1.000 | 1.000 | 1.000 | 1.000 |
| validation | 378 (126) | 1.000 | 1.000 | 1.000 | 1.000 |
| **public_test** | 372 (124) | **0.807** | 0.822 | 0.807 | 0.811 |

Test confusion matrix (rows = real, columns = predicted; rock, paper, scissors): `[103, 6, 15]`, `[0, 100, 24]`, `[0, 27, 97]`.

- **Validation accuracy is misleading here.** The validation images are random picks from the training folder and look almost the same as training images. The official test set is the honest number. The overfitting hint in `train.py` cannot see this gap.
- **Real photos are much worse.** As a probe only, the same model was run on 326 real green-background photos from another source (`gretazehnder/cnn-rock-paper-scissors`, test split): 44% accuracy (rock 23/108, paper 16/106, scissors 106/112). Expect poor webcam results until your own webcam images are added.
- **The confidence threshold does not protect enough.** A plain white box was classified as rock with 77% confidence, and one paper test image as scissors with 95%.

Suggested next steps (team decision, not implemented): collect own webcam images, and add data augmentation.

## Tests performed
**Latest round (data pipeline):** discovery, preparation, training, evaluation on the mirror dataset; live game loop with the trained model and a simulated camera; missing dataset; unextracted zip; no test folder; corrupted and empty files; BMP input; project path with a space and Arabic letters (Linux only); running from another directory. Real webcam and Windows are still untested.

**Earlier round (synthetic data):**
Environment of these tests: **Linux sandbox**, Python 3.12.3, TensorFlow 2.21.0, Keras 3.16.0, opencv-python-headless 4.14.0, NumPy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2. **Not yet repeated on Windows 10** and **no real webcam, no real dataset** were available. Test data = artificial shapes (synthetic) and a simulated camera.

| Test | Result |
|---|---|
| Python syntax of all 10 modules; every import resolves; every `config.X` exists | passed |
| Windows + Python 3.12 dependency resolution (`pip` dry run for `win_amd64`/`cp312`) | passed (every package has a Windows build); a real install on Windows is still to be confirmed |
| `build_cnn()` with real TensorFlow | passed: input (None, 64, 64, 1), output (None, 3), 645,827 parameters (matches the hand calculation) |
| `collect_data.py`, simulated camera (2 training sessions, 1 test session) | passed: correct folders, counts, 300x300x3 PNG files |
| Live preprocessing == training preprocessing (3 camera resolutions, saved PNG round trip) | passed (identical arrays) |
| `prepare_data.py` with planted problems (1 exact duplicate, 1 test image copied into training) | passed: both removed, leakage check passed, whole validation session held out, equal class counts |
| `train.py` 10 epochs, model saved to `.keras` | passed |
| `evaluate.py` loads the saved model; precision, recall, F1, accuracy, confusion matrices, report file | passed (numbers are meaningless: synthetic data) |
| `app.py` main loop with the saved model, simulated camera | passed: valid rounds, win/lose/draw, scores, low-confidence round not counted, `r` reset, `q` quit, camera released |
| `explore_dataset.py` on a synthetic folder; wrong folder and missing argument | passed |
| `game_logic.py`: 9 combinations, 30,000 random computer moves, scores | passed |
| Edge cases: no images, 1 image in a class, everything held out, stale `.npz`, failed `imwrite` | 3 bugs found and fixed (see below), then passed |

**Bugs found and fixed in this round**
1. `prepare_data.py`: too few images per class gave a long scikit-learn error. It now stops with a clear message.
2. `prepare_data.py`: an old `.npz` file of a set that became empty stayed on disk, and `evaluate.py` would have evaluated it. It is now removed.
3. `collect_data.py`: `cv2.imwrite` returns `False` instead of raising an error when saving fails (for example a path with special characters on Windows), so the on-screen counter counted images that did not exist. It now checks the result and prints an error.

**Could not be tested:** real webcam, Windows 10 install, real datasets, real accuracy, the 0.60 confidence threshold on real data.

## Setup on Windows (PowerShell)
Put the project in a short folder path with only plain English letters, for example `C:\Projects\AI-Rock-Paper-Scissors` (TensorFlow has very long internal file names, and OpenCV can fail to read or write images in paths with special characters). Open PowerShell inside the project folder.
```
python --version
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import tensorflow as tf, cv2, numpy, matplotlib, sklearn; print('TF', tf.__version__); print('OpenCV', cv2.__version__); print('NumPy', numpy.__version__); print('scikit-learn', sklearn.__version__)"
python -c "import sys; sys.path.insert(0, 'src'); from model import build_cnn; build_cnn().summary()"
```
The expected Python version is 3.12.x, and the last command should end with `Total params: 645,827`. If PowerShell blocks `Activate.ps1`, use Command Prompt and run `.venv\Scripts\activate.bat` instead. Activate the environment again in every new terminal.

Troubleshooting (known causes, not yet seen on our machines):
- TensorFlow `DLL load failed`: install the Microsoft Visual C++ Redistributable (2015-2022, x64), then restart the terminal.
- Camera does not open: close other programs that use the camera, check Windows Settings > Privacy > Camera, or try another camera number in `cv2.VideoCapture(0)`.
- Harmless Keras warning about `input_shape` and TensorFlow messages about oneDNN or CUDA can be ignored.

## How to run
Run all commands from the project root, with the virtual environment active.

1. Collect own training images (keys `r`, `p`, `s` save an image, `q` quits; one key press = one image, change the hand a little between presses):
```
python src/collect_data.py <person>_<session>
```
2. Collect the unseen-session webcam TEST set (different person or session than any training session):
```
python src/collect_data.py <person>_<session> test
```
3. Extract the Kaggle dataset into `data/raw/` (see "Dataset"), then check it:
```
python src/dataset_discovery.py
python src/explore_dataset.py data/raw/Rock-Paper-Scissors/train
```
4. Prepare, train, evaluate:
```
python src/prepare_data.py
python src/train.py
python src/evaluate.py
```
5. Play (SPACE = play a round, `r` = reset scores, `q` = quit):
```
python src/app.py
```

## Important decisions
- Fixed ROI box instead of MediaPipe: simplest and uses the course's ROI slicing. (The written evaluation of MediaPipe vs simple OpenCV methods that the project brief asks for is not in the repository; the team should add a short comparison to the final report.)
- OpenCV window instead of Streamlit/Tkinter: already taught in the course.
- 64×64 grayscale input: matches the course's single-channel MNIST examples.
- SPACE key starts each round: avoids flickering predictions. The hand is read only at that moment, from the frame where SPACE was pressed.
- Low-confidence rounds are not counted: if the CNN's highest probability is below `CONFIDENCE_THRESHOLD` (0.60 in `config.py`, a starting guess), the screen asks the player to show the hand again. Tune it with real results.
- Own CNN trained on a public dataset plus our own webcam images.

## Known limitations
- **Weak generalisation:** 81% on the official test set, 44% on real photos from another source (see Evaluation results). Own webcam data is needed.
- **No real webcam test and no Windows run yet.** `collect_data.py` and `app.py` were only run with a simulated camera. The position and size of the ROI box on a real camera are unchecked.
- **No hand detection, and no "no hand" handling.** The game reads the fixed green box. If it is empty, or holds a face or the background, the CNN still answers with one of the three gestures. The only protection is the confidence threshold (0.60, an untuned guess). With the trained model a plain white box gave rock at 77 %, which passes the threshold. Options for the team to decide on: test an empty box with the real model first; if it is a problem, collect a fourth class "no hand" (this changes the CNN output from 3 to 4 and needs approval).
- **No data augmentation and no dropout.** The approved plan adds them only if the real training curves show overfitting. A model trained on a clean public dataset may do worse on a real webcam, so this is likely to be needed.
- **Near-duplicates are not detected.** Only exact duplicate files are removed. Protection against near-duplicate leakage relies on one image per key press and on holding out whole sessions (`VALIDATION_SESSIONS`, webcam test set).
- The padding for non-square images (`make_square`) is not used by this dataset (300x300); check `preview_train.png` if you add 300x200 images.
- Anything inside the green box is classified, and a second hand outside the box is ignored.
- Every camera frame is resized to 640x480; a camera with another aspect ratio gives a slightly stretched image (identical for collection, training and play, so it stays consistent).
- The Moroney license discrepancy (CC BY 2.0 vs 4.0) and the CGI description are still to be verified before using that dataset.
- `scikit-learn` is not part of the course libraries; it needs the team's approval.
#   c o m p u t e r _ v i s i o n _ p r o j e c t  
 