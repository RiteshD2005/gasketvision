# GasketVision v0.4 — gasket catalogue + single-gasket mode + phone camera over USB

Implements the research paper *"An Intelligent Computer Vision Framework for Automated Industrial Gasket
Counting"*: one camera at about 45° sees the **top** of a gasket stack and its **side layers**. OpenCV finds
the layer boundaries and turns them into a **count**. Uncertain results are flagged for a human check.

## The big picture: what we build and in what order

**Current scope (v0.4): single gaskets.** You have one sample of each of the 15 gaskets on the VIT trial
sheet and no stacks yet. So the project starts with the paper's *identification* half: photograph one
gasket, and the system recognises which part it is and pulls its record (part no., material, customer,
thickness) from the database. Stack counting comes back when stacks are available. The database and the
app already support both modes.

| Phase | What happens | Status |
|---|---|---|
| **1. Setup** | Install, create the database with your 15 gaskets | ready (this zip) |
| **2. Data collection** | Phone on a stand over USB, photograph every gasket in several sessions | ready (this zip) |
| **3. Identification model** | MobileNetV2 (ImageNet weights, 224×224, two-stage training) learns to recognise each part | next zip |
| 4. App | Photo → predicted part + confidence + database record, "needs human check" below a threshold, confirm/correct, REST API | later |
| 5. Evaluation | Accuracy, macro F1, confusion matrix, transfer-learning ablation, robustness, latency, all from one results file | later |
| 6. Stack counting | OpenCV layer counter + height cross-check (needs real stacks) | when you have stacks |

---

## PHASE 1 — Setup (about 30 minutes, once)

### 1.1 Install Python
Install **Python 3.11** from python.org. On Windows, tick **"Add python.exe to PATH"** in the installer.
Check it in a terminal (Windows: *Command Prompt* or *PowerShell*):

    python --version

### 1.2 Unzip and install the project
Unzip to a simple path without spaces, e.g. `C:\projects\gasketvision`. Then:

    cd C:\projects\gasketvision
    python -m venv .venv
    .venv\Scripts\activate              # Windows   (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt

You'll see `(.venv)` at the start of the prompt. **Every time you open a new terminal**, `cd` into the folder
and run the `activate` line again.

### 1.3 Create the database and run the tests

    python scripts/init_project.py
    python tests/test_part1.py
    python tests/test_part2.py
    python tests/test_part3_camera.py

Every line should print `PASS`. If something fails, send me the full output.

### 1.4 Your gasket catalogue (already filled in from the VIT trial sheet)
`catalogue/gaskets.csv` holds the 15 gaskets from the sheet. Each has a short **code** used as the label
(SS1–SS3 stainless steel, RCS1, GR1–GR2 graphite, PA1–PA4 paper, SI1–SI3 silicone, RU1–RU2 rubber), plus part
no., material, customer and thickness. `init_project.py` loads it into a new database.

**Coming from v0.3?** Your database still has the placeholders G1/G2/G3. Run this once:

    python scripts/load_catalogue.py --drop-unused

**Check the 5 rows marked VERIFY.** Their part numbers were hard to read on the handwritten sheet (SS1, SS2,
RCS1, SI3; PA3 "Flexoid?"). Compare each with the real part, correct `catalogue/gaskets.csv` in
Excel/Notepad, and run `python scripts/load_catalogue.py` again (or edit in the **Gasket types** tab: click a
row). Set `needs_verify` to 0 once checked. The sheet's "Tolerance of Thickness" column was empty; fill it in
when you know it.

---

## PHASE 2 — Phone camera + data collection

### 2.1 Connect the phone (Android, recommended way)
This way gives **full-resolution photos** (e.g. 4000×3000) with autofocus, which you need to see thin seams
between gaskets. It goes through the USB cable, so no Wi-Fi is needed.

1. **Install the app**: "IP Webcam" (by Pavel Khlebovich) from the Play Store.
2. **App settings** (open IP Webcam and scroll):
   - *Video preferences → Photo resolution*: the **highest** available;
   - *Video preferences → Video resolution*: 1280×720 (this is only the live view, so it stays smooth);
   - *Focus mode*: **Macro** if your phone offers it, otherwise *Continuous picture*.
   - Leave everything else as it is. At the bottom tap **Start server**. (The IP address it shows doesn't
     matter; we use USB.)
3. **Turn on USB debugging** (once): *Settings → About phone → tap "Build number" 7 times* → go back →
   *Developer options → USB debugging: ON*.
4. **Install adb** (once): on your laptop, download **"SDK Platform-Tools for Windows"** from
   `developer.android.com/tools/releases/platform-tools`. Unzip it so that this file exists:
   `C:\projects\gasketvision\tools\platform-tools\adb.exe` (create the `tools` folder yourself).
5. **Plug in** the phone with a USB **data** cable (some cheap cables only charge). On the phone pick
   *File transfer* if asked, and tap **"Allow USB debugging" → Always allow**.
6. Start the app (step 2.3), open the **Camera** tab, choose *"Android + IP Webcam app over USB"* and press
   **Save & connect phone over USB**. A full-resolution **test photo** should appear on the right.

From the command line, `python scripts/phone_check.py` does the same check and saves `reports/camera_test.jpg`.

**Is your phone not detected?**
- `adb` sees nothing: try another cable or another USB port, check USB debugging is on, and switch the
  phone's USB mode to *File transfer*. Some phones (often Samsung, Xiaomi) need their maker's USB driver on Windows.
- "unauthorized": unlock the phone and accept the popup.
- After you unplug and replug, press *Save & connect* again (the app also retries by itself).
- IP Webcam stopped: the phone may have killed it to save battery. Disable battery optimisation for IP Webcam,
  keep the phone **plugged in**, and leave IP Webcam on screen.

### 2.2 Other options
- **iPhone, or Android without adb**: install **DroidCam** or **Iriun Webcam** on the phone *and* its
  desktop client on the laptop, and connect them over USB. Then in the **Camera** tab choose
  *"Phone as USB webcam"*, press **Find USB webcam devices**, and type in the index that isn't 0 (0 is
  usually the laptop's own camera). Resolution is lower (usually 1920×1080), so the phone must be closer.
- **Demo**: synthetic images, only for trying out the buttons. Saving is blocked in demo mode.

### 2.3 Start the app

    python scripts/run_server.py

Open **http://127.0.0.1:8000** in Chrome or Edge. Stop the app with `Ctrl + C` in the terminal.

### 2.4 Build the capture rig (this decides your results)
- **Phone on a stand/tripod**, looking down at the stack at **about 45°**, 15–30 cm away. It must **not
  move** during a session. Mark its position with tape.
- **Background**: plain and matte, and contrasting with the gasket (dark rubber → white/light-grey paper;
  shiny metal → matte dark cloth). Tape a paper sheet down and **mark the stack spot** on it with a small cross.
- **Light**: soft and even from both sides, like two desk lamps or daylight. Avoid direct reflections on
  metal gaskets and hard shadows across the side of the stack.
- In live view the stack should fill a good part of the frame, and you should see **both** the top ring **and**
  all the side layers, sharp.

### 2.5 How to photograph SINGLE gaskets (your case now)
In the **Collect** tab, keep **Single gasket** selected (the count is fixed to 1).

1. **Session ID** = one sitting with one setup, e.g. `S01-white-lamp`. Change it whenever you change the
   **background, lighting, room or day**. Sessions are what the train/val/test split is built from.
2. Pick the gasket in the dropdown (or click its chip under *This session*). The card shows its database
   record. The Sample ID stays the same for that gasket in every session, since it's the same physical piece.
3. Take **8 photos** of that gasket, changing something each time: turn it (0°, 45°, 90°...), move it around
   the frame, **flip it over**, shift the phone angle slightly (mostly 45°, a few from straight above). Draw
   the ROI around the gasket.
4. Do this for **all 15 gaskets** in the session. The chips turn green at 8 photos, and the session is done at 15/15.
5. Next session: change the background (white paper → grey card → dark cloth), the light (lamp → daylight
   → light from one side) or the day, and repeat.

**Target: 7 sessions × 15 gaskets × 8 photos ≈ 840 photos** (about 1 hour per session once you're quick).
The minimum to train at all is 5 sessions.

**Why sessions and not "physical stacks":** you have one piece of each gasket, so every photo of SS3 shows the
same object. The split therefore keeps **whole sessions** apart: test photos come from a background/light
combination the model never saw in training. This deviates from the paper's "split by physical stack". Say
so in the paper, and note that recognising *other* pieces of the same part is not yet tested (getting a 2nd
sample of each part would fix that).

### 2.5b How to photograph STACKS (later, when you have them)
In the app's **Collect** tab:

1. Pick the **gasket type**. Physically **count** the gaskets in your hand, build the stack, and type the count.
2. **Session ID** = one capture sitting (day + setup), e.g. `S-20261121-lab`. Change it when you change the
   day, room, lighting or background.
3. Press **Phone live view** and check the framing. Press **Take photo** (or `Space`).
4. **Drag a rectangle (ROI)** around the stack, covering the top and the side layers with a small margin. It
   stays for the next photos while "Keep the same ROI" is ticked.
5. Press **Save** (or `Enter`). The live view comes back by itself.
6. Take **3 photos of the same stack**, each slightly different: turn the stack ~90°, or push it a few mm
   off the mark. Keep the Stack ID.
7. **Take the stack apart, build the next one** (a new count), press **New stack**, and repeat.

**Rules (they come from the paper and protect your results):**
- A **physical stack** = one build. Rebuild the stack → press **New stack** (a new ID), even with the same
  count. Photos of one stack always stay together in train *or* val *or* test.
- The count you type must be **physically verified**. Count twice for stacks over 10.
- If the quality check refuses a photo, **retake it** (focus, light). Use "Save anyway" only when the photo
  really looks fine. The check measures inside your ROI, so draw the ROI first.

**How much to collect (aim for this before Phase 3):**

| | Minimum | Good (for the paper) |
|---|---|---|
| Physical stacks per gasket type | 20 | 30–40 |
| Photos per stack | 3 | 3 |
| Stack sizes | spread over 2–20, e.g. 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20 | same, each size 2–3 times |
| Sessions (days/lighting) | 2 | 3+ |

So you need **at least 20 gaskets of each type**. Example: 3 types × 30 stacks × 3 photos = 270 photos. At
about 30 seconds per photo with the rig set up, that's roughly 2–3 hours, split over 2–3 days.

The **Dataset** tab shows coverage per type and warns about gaps (too few stacks, too few sizes, a single
session).

### 2.6 Freeze the split (when collection is done)

    python scripts/make_split.py --source real

With one sample per gasket it automatically splits **by session** (e.g. 7 sessions → 5 train, 1 val, 1 test).
With several stacks per type it splits by physical stack (70/15/15). **It's frozen.** If you collect more
later and run it again, only the new photos are assigned and old ones never move, so the test photos stay
"unseen" for the paper. Don't use `--reshuffle` once you've looked at test results. It warns you if some
gasket has no photos in val or test (photograph every gasket in every session!).

**Back up the `data` folder** (photos + `gasketvision.db`) to a drive or cloud. It's your dataset.

---

## PHASE 3 — Identification model (comes with the next zip)

Here we follow the paper's Section IV-D:

1. **Install PyTorch** (the next README gives the exact command for your laptop: with NVIDIA GPU or CPU-only).
2. **Train**: MobileNetV2 with ImageNet weights, a new 15-class head and 224×224 input. Stage 1 trains only
   the head (learning rate 1e-3) and stage 2 fine-tunes the upper layers at a lower rate. The model is chosen on
   **val** photos only. The ROI you drew is the crop, and augmentation is limited to small rotations,
   shifts and brightness changes. CPU training takes roughly 15–40 minutes for ~800 photos; a GPU takes a few minutes.
3. **Result on val**: accuracy, macro F1 and a confusion matrix, so you see which parts get confused
   (expect the three 0.20 mm stainless parts, or similar-looking papers).
4. **Ablation** (paper Table V): the same data trained from scratch vs frozen features vs fine-tuned.
5. The **test** session is only used once, in Part 5, for the paper's numbers.

## Daily commands (cheat sheet)

    cd C:\projects\gasketvision
    .venv\Scripts\activate
    python scripts/run_server.py          # then open http://127.0.0.1:8000
    python scripts/phone_check.py         # camera problems? test from the command line

## What's in the code

| File | What it does |
|---|---|
| `catalogue/gaskets.csv` | **Your 15 gaskets** (from the VIT trial sheet): edit here, reload with `scripts/load_catalogue.py` |
| `gasketvision/camera.py` | Phone camera: IP Webcam over USB (adb forward), USB webcam apps, demo |
| `gasketvision/app.py` | Web server + API (`/api/camera/*`, `/api/capture`, ...) |
| `gasketvision/static/index.html` | The browser UI (Collect / Dataset / Gasket types / Camera) |
| `gasketvision/services.py` | Saving a labelled photo: validation, duplicate check, quality check |
| `gasketvision/quality.py` | Blur, brightness, contrast and glare check (inside the ROI) |
| `gasketvision/splits.py` | Frozen 70/15/15 split by physical stack + leakage checks |
| `gasketvision/db.py` | SQLite database (specs, stacks, images, results) |
| `gasketvision/synth.py` | Synthetic stacks, **smoke tests only, never reported** |
| `gasketvision/config.py` | Every tunable number (quality thresholds, split ratios, seed) |

## Changes in v0.4
- Database filled with the 15 gaskets from the VIT trial sheet (`catalogue/gaskets.csv`, `scripts/load_catalogue.py`).
  New fields: part no., customer, thickness tolerance, shape, notes, "needs verify". Diameters are optional.
- **Single-gasket mode** (default): count fixed to 1, one Sample ID per gasket, the selected gasket's database
  record on screen, a per-session checklist of all 15 gaskets.
- Session and split are stored **per photo**. `make_split.py` chooses session-split automatically for
  single samples (frozen, with leakage checks).
- Existing v0.3 databases upgrade themselves (new columns added, nothing lost).

## Changes in v0.3
- Phone as a camera over USB (IP Webcam + adb, or DroidCam/Iriun), live view, full-resolution capture,
  `Space`/`Enter` shortcuts, ROI kept between photos, live view resumes after saving.
- The split is frozen: re-running only assigns new stacks. Leakage check also catches the same photo in two splits.
- The same photo file can't be saved twice.
- The quality check measures inside the ROI (a dark stack on a white table no longer fails).
- No orphan files if a database write fails. Tests no longer change global settings.

## Notes for the paper
- The paper says "smartphone in macro mode". IP Webcam uses the phone's main camera; many phones don't expose
  the separate macro lens to apps. If yours doesn't, write: *main camera at 15–30 cm with macro/close focus mode*.
- Record your phone model, photo resolution, distance, angle, light and background. Section IV-I of the paper
  asks for it.
- The quality thresholds in `config.py` are starting points. If you change them, note the final values.
