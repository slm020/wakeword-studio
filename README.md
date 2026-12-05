# Wakeword Studio

Train your own wake word for ESPHome voice assistants (`micro_wake_word`) in a web page, using **your own
voice** plus thousands of synthetic voices. Works on NVIDIA and AMD graphics cards, or slowly on CPU only.

## What it does

- **Record yourself** in the browser (on the computer, or on your phone over HTTPS), in separate sessions
  (rooms, distances, moods). Whole sessions can be kept back so the test uses recordings it never trained on.
- **Make synthetic voices** with three engines:
  - [Piper](https://github.com/OHF-Voice/piper1-gpl): hundreds of speakers, British and/or American.
  - [Kokoro](https://github.com/hexgrad/kokoro): natural voices, blended to make new in-between voices.
  - [OmniVoice](https://github.com/k2-fsa/OmniVoice): **clones of your own voice** from a few read sentences,
    plus invented voices from descriptions ("female, elderly, low pitch, british accent"), optionally whispered.
- **Check every clip with Whisper**. Synthetic voices often mispronounce names ("Claude" becomes "clawed"),
  and training on those makes a confused model. Clips that don't clearly say the wake word are dropped, and so
  are near-miss clips that accidentally do.
- **Train** with [microWakeWord](https://github.com/kahrendt/microWakeWord) (the same model ESPHome runs).
- **Test it like a real speaker does**: the quantised streaming model, the ESPHome sliding window, your
  held-out recordings, voices never trained on, background noise, near-miss phrases (listed per phrase) and
  hours of background chatter. It recommends a cutoff for the number of false wake-ups you accept per hour.
- **Try it** by speaking into the browser, **compare** models side by side, and **export** the `.tflite` +
  `.json` for ESPHome.

## What you need

- Linux with an **NVIDIA** card (driver 570 or newer; 6 GB+ VRAM recommended) or an **AMD** card supported
  by ROCm 6.4+, or no GPU (training then takes many hours).
- About **35 GB** free disk: ~10 GB for the software and models, ~22 GB for the shared training datasets.
- `git`, `curl`, and ideally `espeak-ng`, `ffmpeg` and `openssl`.

## Install (script)

- `git clone https://github.com/slm020/wakeword-studio && cd wakeword-studio`
- `./install.sh` (detects NVIDIA / AMD / CPU; see `./install.sh --help` for options)
- `./studio ui` and open <http://localhost:7860>
- To record from your phone: `./studio ui --https`, then open `https://<computer-ip>:7860` on the phone and
  accept the certificate warning once (browsers only allow the microphone over HTTPS).

## Install (container)

- NVIDIA (needs `nvidia-container-toolkit`):
  - `podman build -f containers/Containerfile.nvidia -t wakeword-studio:nvidia .`
  - `podman run --rm -it --device nvidia.com/gpu=all -p 7860:7860 -v ~/wakeword-studio-data:/data:Z wakeword-studio:nvidia`
- AMD:
  - `podman build -f containers/Containerfile.amd -t wakeword-studio:amd .`
  - `podman run --rm -it --device /dev/kfd --device /dev/dri --group-add keep-groups --security-opt seccomp=unconfined -p 7860:7860 -v ~/wakeword-studio-data:/data:Z wakeword-studio:amd`
- Docker works the same way (`--gpus all` for NVIDIA, `--group-add video` for AMD).

## Check the install

- `./studio doctor` shows whether PyTorch and TensorFlow can see your GPU.
- `WWSTUDIO_HOME=~/wwstudio-demo ./studio demo` runs every step end to end on tiny fake data (a few
  minutes on a GPU). The model it makes is useless; it only proves everything works.

## Making a wake word

1. **Create** a project with your phrase.
2. **Wake word tab**:
   - *What the voices say*: phonetic spellings are fine (`hey dobbee`).
   - *What Whisper should hear*: the real spelling (`hey dobby`).
   - *Near-misses*: phrases that sound close but are clearly different (`hello clara`, `hello clive`).
     **Never** add exact sound-alikes (`hey clawed` for `hey claude`): the model can't separate them and
     goes deaf to the real thing.
3. **Record tab**: 50-100 wake words over at least two sessions, a few near-misses, and 3-5 read
   sentences for voice cloning. Get other people in the house to record too.
4. **Voices tab**: generate. Listen to a few clips of each set.
5. **Whisper check tab**: run it, then look at what it rejected.
6. **Train tab**: download the shared datasets once (or link folders you already have), then press
   *Features → Train → Test → Export*.
7. **Test tab**: read the per-set results. If it misses your voice, record more sessions; if a near-miss
   phrase fires, add more clips of that phrase.
8. **Export tab**: copy both files into your ESPHome config folder and point `micro_wake_word` at the `.json`.

## Optional: ignore TV and films

If the TV keeps waking your speakers, tick **Settings → Ignore TV and films** and pick a folder of films / TV
episodes you own (ideally 50+ different titles; or `./studio tv --videos ~/Videos --project NAME`). Then train again.

It takes one random 15-minute chunk from up to 90 titles (one video per folder) and holds every 5th title back
for testing. The rest is used as things that must NOT wake it, clean and with a room echo, and is also mixed in
*behind* your wake word clips so the model doesn't learn "background talking = no" and go deaf in noise. The test
results then show TV false wake-ups per hour. Needs `ffmpeg`. Nothing leaves your computer.

Off by default. In the author's own tests this cut TV false wake-ups from 2.67 to 0.67 per hour at the same
recall; this packaged version of the step has not had a full run yet.

## Where things are kept

- Data: `~/wakeword-studio-data` (change with `WWSTUDIO_HOME=/path`): `projects/<name>/` holds recordings,
  clips, features and runs; `data/` holds the shared datasets.
- Already have an old microWakeWord notebook folder? In the Train tab, *Link* it (or
  `./studio data --link /path/to/notebooks`) to reuse `mit_rirs`, `fma_16k`, `audioset_16k` and
  `negative_datasets` instead of downloading them again.

## Command line

Everything in the UI is also a command: `./studio --help`. For example
`./studio pipeline hello_claude --from check` runs the check, features, training, test and export in order.

## Status

- Tested: the full pipeline on CPU (`./studio demo`: Piper, Kokoro, Whisper check, features, training,
  ESPHome-style test, export), and the web UI's handlers. The tester's probabilities match microWakeWord's
  own inference exactly.
- OmniVoice (cloning / designed voices) is wired to its documented API but has not generated audio here yet.
- The NVIDIA stack (TensorFlow 2.21 with pip CUDA, PyTorch cu128) is the one the author trains with, but this
  packaging has not had a GPU run yet: `./studio doctor` runs a small GPU test in both environments.
- **AMD is untested** (built from AMD's published `tensorflow-rocm` and PyTorch ROCm wheels).
- The container files have not been built yet.
- The *Ignore TV and films* step is packaged from the author's working scripts but has not had a full run in the app yet.

## Licences and credits

- This project: GPL-3.0-or-later (it uses Piper, which is GPL-3.0).
- microWakeWord (Apache-2.0) by Kevin Ahrendt; its pre-computed negative datasets are downloaded from
  Hugging Face (`kahrendt/microwakeword`).
- Piper voices, Kokoro, OmniVoice and Whisper are downloaded from their own projects under their own
  licences. Check them before using models commercially.
- Training audio: MIT room impulse responses, Free Music Archive, AudioSet.
