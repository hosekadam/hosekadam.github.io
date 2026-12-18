# Transcribing a Czech/Slovak meeting recording locally with whisper.cpp on an AMD GPU

**AI-generated summary.** This post was written by an AI assistant (Claude) from a real working session. It describes how we turned a 45-minute MP4 recording of a Czech/Slovak meeting into a usable transcript, an English translation and a summary. The commands are the ones actually used. The explanations and troubleshooting notes come from problems we actually hit.

## The goal

- **Input:** an MP4 recording (about 45 minutes) of a technical meeting. People spoke **Czech and Slovak**, often switching mid-conversation, with lots of English technical terms mixed in.
- **Output:** a usable transcript, then an **English translation** and a **detailed summary**.
- **Constraints:** run the transcription **locally**, on my own hardware. Quality matters more than speed.

**My setup**

- Fedora Linux (GCC 16, Python venv available)
- AMD **Radeon RX 6700 XT** (RDNA2, 12 GB VRAM)
- `ramalama` with Podman already installed

## Choosing the solution

| Option | Verdict |
|---|---|
| **A cloud LLM (e.g. Claude Opus) directly** | ❌ It can't take audio or video as input. It's great for **cleaning up, translating and summarizing** the text afterwards, though. |
| **ramalama** | ❌ My version only offers the `llama.cpp`, `mlx` and `vllm` runtimes (check `ramalama --help` → `--runtime`). There's no Whisper / speech-to-text runtime. |
| **faster-whisper / PyTorch Whisper** | ⚠️ These are mostly built around CUDA. On AMD you'd need ROCm, and the RX 6700 XT (gfx1031) isn't officially supported. It needs the `HSA_OVERRIDE_GFX_VERSION=10.3.0` workaround. |
| **whisper.cpp with the Vulkan backend** | ✅ **Chosen.** Vulkan works out of the box on AMD with the Mesa RADV driver. There's no ROCm hassle, and it's fast enough to run the largest model. |

**Model choice:** OpenAI's **`large-v3`**, the most accurate multilingual Whisper model. It needs about 3 GB of VRAM, so it fits easily into 12 GB. `large-v3-turbo` is faster, but it's a bit less accurate for less common languages like Czech and Slovak.

**Final pipeline:**

```
MP4 ──ffmpeg──▶ 16 kHz mono WAV ──whisper.cpp (large-v3, Vulkan, VAD)──▶ .txt / .srt ──LLM──▶ cleaned transcript, translation, summary
```

---

## Step 1 – Install build dependencies (Fedora)

```bash
sudo dnf install git cmake gcc-c++ vulkan-headers vulkan-loader-devel glslc spirv-headers-devel ffmpeg-free
```

| Package | Why |
|---|---|
| `git`, `cmake`, `gcc-c++` | Fetch and compile whisper.cpp |
| `vulkan-headers`, `vulkan-loader-devel` | Vulkan API headers and library to link against |
| `glslc` | Compiles the GPU shaders used by the Vulkan backend |
| `spirv-headers-devel` | Needed by the ggml Vulkan backend at configure time (see Troubleshooting) |
| `ffmpeg-free` | Extracts and converts audio from the MP4. The full `ffmpeg` from RPM Fusion also works. |

Optional check that the GPU is visible to Vulkan (needs `vulkan-tools`):

```bash
vulkaninfo --summary | grep -i deviceName
```

## Step 2 – Build whisper.cpp with Vulkan

```bash
git clone https://github.com/ggml-org/whisper.cpp
cd whisper.cpp
cmake -B build -DGGML_VULKAN=1
cmake --build build -j --config Release
```

| Command / arg | Meaning |
|---|---|
| `cmake -B build` | Configure the project into a separate `build/` directory |
| `-DGGML_VULKAN=1` | Enable the **Vulkan GPU backend** in ggml, the tensor library under whisper.cpp |
| `cmake --build build` | Compile what was configured in `build/` |
| `-j` | Compile in parallel using all CPU cores |
| `--config Release` | Optimized release build |

The main binary ends up at `./build/bin/whisper-cli`.

## Step 3 – Download the models

```bash
./models/download-ggml-model.sh large-v3
./models/download-vad-model.sh silero-v5.1.2
```

| Command | Meaning |
|---|---|
| `download-ggml-model.sh large-v3` | Downloads `models/ggml-large-v3.bin` (about 3 GB, full FP16 precision, no quantization) |
| `download-vad-model.sh silero-v5.1.2` | Downloads `models/ggml-silero-v5.1.2.bin`, a tiny **voice activity detection** model. It lets whisper.cpp skip silence and non-speech, which is where Whisper tends to make up text. |

## Step 4 – Extract audio from the MP4

```bash
ffmpeg -i input.mp4 -ar 16000 -ac 1 -c:a pcm_s16le /tmp/audio.wav
```

| Arg | Meaning |
|---|---|
| `-i input.mp4` | Input file |
| `-ar 16000` | Resample to **16 kHz**, the sample rate Whisper is trained on |
| `-ac 1` | Downmix to **mono** |
| `-c:a pcm_s16le` | Uncompressed 16-bit PCM WAV, which whisper.cpp reads directly |
| `/tmp/audio.wav` | Output file |

Tip: if the video has several audio tracks, check with `ffprobe input.mp4` and choose the right one with `-map 0:a:N`.

**Optional, only for noisy recordings:**

```bash
ffmpeg -i input.mp4 -af "highpass=f=80,lowpass=f=8000,loudnorm" -ar 16000 -ac 1 /tmp/audio.wav
```

`highpass` removes low-frequency rumble, `lowpass` removes high-frequency hiss, and `loudnorm` evens out the volume. Avoid aggressive noise reduction, because it often makes Whisper *worse*.

## Step 5 – Make a short test clip first

Don't experiment on 45 minutes of audio. Cut out about 5 minutes that represent the whole file (both languages, several speakers):

```bash
ffmpeg -i input.mp4 -ss 00:05:00 -t 300 -ar 16000 -ac 1 -c:a pcm_s16le /tmp/sample.wav
```

| Arg | Meaning |
|---|---|
| `-ss 00:05:00` | Start at 5:00 |
| `-t 300` | Take 300 seconds (5 minutes) |

## Step 6 – Transcribe (final command)

```bash
./build/bin/whisper-cli -m models/ggml-large-v3.bin -f /tmp/audio.wav \
  -l cs -bs 8 -bo 8 \
  --vad -vm models/ggml-silero-v5.1.2.bin \
  -mc 0 \
  -otxt -osrt -of ~/Downloads/transcript
```

| Arg | Meaning |
|---|---|
| `-m models/ggml-large-v3.bin` | Model to use |
| `-f /tmp/audio.wav` | Input audio |
| `-l cs` | Language hint: Czech. With mixed Czech and Slovak, `cs` worked well and the Slovak words stayed mostly Slovak. Use `sk` if Slovak dominates, or `auto` to let Whisper detect the language. |
| `-bs 8` | **Beam size 8.** Decoding keeps 8 candidate transcriptions in parallel. It's slower but more accurate than the default. |
| `-bo 8` | **Best of 8.** Number of candidates sampled when Whisper falls back to temperature sampling on difficult segments. |
| `--vad` | Enable voice activity detection, so only speech segments are transcribed |
| `-vm models/ggml-silero-v5.1.2.bin` | Path to the VAD model |
| `-mc 0` | **Max context 0.** Don't feed the previous text into the next segment. This **fixed a repetition loop** (see Troubleshooting). Side effect: it also cancels `--prompt`. |
| `-otxt` | Write a plain-text transcript |
| `-osrt` | Write an `.srt` subtitle file with timestamps, which is handy for finding passages in the recording |
| `-of ~/Downloads/transcript` | Output path without extension. Produces `transcript.txt` and `transcript.srt`. |

When it starts, check the log for your GPU, e.g.:

```
ggml_vulkan: 0 = AMD Radeon RX 6700 XT (RADV NAVI22) (radv) | ... 
whisper_backend_init_gpu: using Vulkan0 backend
```

If you don't see this, it's running on the CPU, which works but is much slower.

**Optional, a prompt with names and terms:** `--prompt "Technická porada: git submodule, hermetic build, Konflux, ..."` pushes Whisper toward the correct spelling of names and jargon. Write it in the target language and style. But `-mc 0` cancels the prompt. Some newer builds have a flag that keeps the initial prompt (`whisper-cli --help | grep -i prompt`). If yours doesn't, choose between the prompt and protection against loops. In my case, `-mc 0` plus LLM cleanup afterwards was the better deal.

## Step 7 – Clean up, translate and summarize with an LLM

Whisper's output was readable, but it still had typical problems:

- **Misheard technical terms:** "Conflex" → Konflux, "KSL"/"KESON" → Kessel, "Farmen CTL" → foremanctl, "Pixis" → Pyxis, "javnu a jesnu" → YAML and JSON
- **Missing punctuation and speaker changes**
- **A few garbled passages,** mostly crosstalk

I gave the `.txt` to an LLM (Claude) with some context about the topic and asked for three files:

1. **Cleaned transcript** in the original languages: terms fixed, sections by topic, timestamps taken from the `.srt`, and unclear spots marked with `[?]` / `[unintelligible]` instead of being silently "fixed".
2. **English translation** of the cleaned transcript.
3. **Detailed summary:** key takeaways, topic-by-topic notes, action items, open questions and a glossary.

Tips for this step:

- **Give context:** the meeting topic, participant names, product names. The more context, the better the term corrections.
- **Ask for uncertainty markers.** An LLM will happily "fix" a garbled sentence into something plausible but wrong.
- **Check numbers, dates and names yourself.** These are the things Whisper most often mishears.

---

## Troubleshooting

### 1. CMake error: `Could not find a package configuration file provided by "SPIRV-Headers"`

```
-- Found Vulkan: /usr/lib64/libvulkan.so (found version "1.4.341") found components: glslc missing components: glslangValidator
CMake Error at ggml/src/ggml-vulkan/CMakeLists.txt:14 (find_package):
  Could not find a package configuration file provided by "SPIRV-Headers"
```

**Fix:** install the SPIR-V headers, then reconfigure from scratch:

```bash
sudo dnf install spirv-headers-devel
rm -rf build
cmake -B build -DGGML_VULKAN=1
cmake --build build -j --config Release
```

`rm -rf build` removes the cached failed configuration. The `missing components: glslangValidator` line is only a warning. `glslc` was found, and that's enough. Install `glslang` if it ever becomes an error.

### 2. `failed to open VAD model 'models/ggml-silero-v5.1.2.bin'`

```
whisper_vad_init_from_file_with_params: failed to open VAD model 'models/ggml-silero-v5.1.2.bin'
whisper_full: failed to compute VAD
./build/bin/whisper-cli: failed to process audio
```

**Cause:** `--vad` was used, but the VAD model had never been downloaded.
**Fix:** `./models/download-vad-model.sh silero-v5.1.2` from inside the whisper.cpp directory, then check with `ls models/ | grep -i silero`.


### 3. The same word repeated dozens of times

In the test clip, the standard `large-v3` model suddenly printed `Ano.` about 30 times in a row and **lost several minutes of actual conversation**:

```
Ano.
Ano.
Ano.
...
```

**Cause:** a classic Whisper failure. The previous segment's text is fed in as context, and the model gets stuck repeating it. It happens especially around short replies, pauses or crosstalk.
**Fix:** add **`-mc 0`** (no previous-text context). The full run with `-mc 0` had no loops. `--vad` also helps, because it removes the silences that often trigger this.

### 4. A Czech fine-tuned model produced worse results than the standard model

I tried [`mikr/whisper-large-v3-czech-cv13`](https://huggingface.co/mikr/whisper-large-v3-czech-cv13), a `large-v3` fine-tuned on Czech Common Voice. It's in Hugging Face Transformers format, so it has to be converted for whisper.cpp first:

```bash
cd whisper.cpp

# Python environment for the converter (CPU-only PyTorch is enough and much smaller)
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers numpy huggingface_hub

# Download the HF model (~3.2 GB) – kept outside the repo, it's only conversion input
hf download mikr/whisper-large-v3-czech-cv13 --local-dir ~/models/whisper-cs-hf

# The converter needs OpenAI's whisper repo for its mel filter file
git clone --depth 1 https://github.com/openai/whisper ~/models/openai-whisper

# Convert to ggml (FP16)
mkdir -p ~/models/whisper-cs-ggml
python3 models/convert-h5-to-ggml.py ~/models/whisper-cs-hf ~/models/openai-whisper ~/models/whisper-cs-ggml
mv ~/models/whisper-cs-ggml/ggml-model.bin models/ggml-large-v3-czech.bin
```

| Command / arg | Meaning |
|---|---|
| `pip install torch --index-url .../cpu` | Install CPU-only PyTorch. The conversion doesn't need a GPU, and this avoids a multi-GB download. |
| `hf download <repo> --local-dir <dir>` | Hugging Face CLI. Downloads all files of a model repo into a folder. |
| `git clone --depth 1` | Shallow clone (latest commit only). Only `whisper/assets/mel_filters.npz` is needed from it. |
| `convert-h5-to-ggml.py <hf_model> <openai_whisper_repo> <out_dir>` | Converts HF weights, tokenizer and mel filters into a single whisper.cpp `ggml-model.bin`. Add a 4th argument to output FP32 instead of FP16. |

Notes:
- **After converting, you can delete** `~/models/whisper-cs-hf`, `~/models/openai-whisper` and the `.venv`.
- **The conversion runs on the CPU** and needs about 8 GB of RAM.

**Result:** the conversion worked (the model loaded fine on the GPU), but the transcript was **really bad**, with many made-up words ("zakvatink", "Gidl za moduly", "Happy Gateway"). Disabling timestamps and context (`-nt -mc 0`) didn't help enough.

**Why:**
- **Short training clips:** it was trained on short, clearly read sentences. Long, spontaneous, multi-speaker conversation is very different.
- **Timestamps and context:** typical Hugging Face fine-tuning doesn't train timestamp prediction or previous-text context, and whisper.cpp's long-form transcription relies on both.
- **Czech only:** Slovak speech gets bent into Czech.

**Lesson:** a lower word error rate on the model card (measured on Common Voice) doesn't mean better results on *your* audio. **Always A/B test on a short clip:**

```bash
# Standard model
./build/bin/whisper-cli -m models/ggml-large-v3.bin -f /tmp/sample.wav \
  -l cs -bs 8 -bo 8 --vad -vm models/ggml-silero-v5.1.2.bin \
  -otxt -of /tmp/sample-stock

# Fine-tuned model, without timestamps and context
./build/bin/whisper-cli -m models/ggml-large-v3-czech.bin -f /tmp/sample.wav \
  -l cs -bs 8 -bo 8 --vad -vm models/ggml-silero-v5.1.2.bin \
  -nt -mc 0 -otxt -of /tmp/sample-czech
```

`-nt` = no timestamps. The standard `large-v3` clearly won, apart from the repetition loop, which `-mc 0` fixed (see #4).

### 5. Other things worth checking if the output is bad

- **Listen to the WAV you extracted.** Wrong audio track, background music, a distant microphone or overlapping speakers hurt more than anything else.
- **Check that the GPU is actually used.** Look for `using Vulkan0 backend` in the log.
- **Try `large-v2`.** It sometimes makes up less text than `large-v3`. Running both and comparing the passages where they disagree is a cheap way to catch errors.

---

## TL;DR

```bash
# deps (Fedora)
sudo dnf install git cmake gcc-c++ vulkan-headers vulkan-loader-devel glslc spirv-headers-devel ffmpeg-free

# build
git clone https://github.com/ggml-org/whisper.cpp && cd whisper.cpp
cmake -B build -DGGML_VULKAN=1 && cmake --build build -j --config Release

# models
./models/download-ggml-model.sh large-v3
./models/download-vad-model.sh silero-v5.1.2

# audio
ffmpeg -i input.mp4 -ar 16000 -ac 1 -c:a pcm_s16le /tmp/audio.wav

# transcribe
./build/bin/whisper-cli -m models/ggml-large-v3.bin -f /tmp/audio.wav \
  -l cs -bs 8 -bo 8 --vad -vm models/ggml-silero-v5.1.2.bin -mc 0 \
  -otxt -osrt -of transcript
```

Then give `transcript.txt` to an LLM, with context, for cleanup, translation and summary.

**What worked best:**
- Standard **`large-v3`** with beam search, plus **VAD** and **`-mc 0`**, on **Vulkan**
- Followed by **LLM post-processing**, with uncertain spots explicitly marked
- A fine-tuned "Czech" model wasn't worth it for long, mixed Czech/Slovak conversation.
