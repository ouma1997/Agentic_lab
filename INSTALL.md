# Installing Agentic Lab

Two environments are installed side by side:

1. **Agentic Lab** itself (Python 3.13): the agent, its tools and skills, the tests.
2. **The model server** (Python 3.12, vLLM): Qwen3.8-27B behind an OpenAI-compatible API at
   `http://127.0.0.1:8000/v1`, which every role in `models.yaml` uses by default.

They are kept apart because vLLM pins its own PyTorch and CUDA libraries. The server can also run
on another machine (step 3).

## Requirements

| | Needed | Notes |
|---|---|---|
| Operating system | 64-bit Linux (x86-64) | the unit tests and cloud models also work without a GPU |
| GPU, for the local model | NVIDIA GPU; for the GPU requirements (memory, architecture), refer to the instructions from the model vendor ([Qwen3.8-27B-FP8 model card](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)) | With several GPUs the model is split over them (`TP=`). The server takes 85% of each GPU's memory (`GPU_UTIL`) and uses the 65,536-token context of the manuscript. With less GPU memory, part of the weights can be kept in RAM (CPU offloading, step 2c), but generation becomes much slower |
| GPU memory for the image skills | about 3–4 GB, within the 15% the server leaves free | Cellpose-SAM (segmentation) and CLIP (joint embedding). Both fall back to the CPU, more slowly |
| NVIDIA driver | supports CUDA 13.0 (driver 580 or newer) | for the vLLM 0.32 / PyTorch 2.13 wheels |
| Memory (RAM) | 32 GB; 64 GB recommended | plus the amount offloaded, with CPU offloading |
| Disk | about 60 GB free, preferably on an SSD | see below; the model loads at disk speed |
| Network | for installation, and at run time for literature and database searches | PubMed, Europe PMC, OpenAlex, NCBI, UniProt and others; none needs a key |

Disk use:

| Item | Size |
|---|---|
| Qwen3.8-27B-FP8 weights | 29 GB |
| vLLM environment | about 8–10 GB |
| Agentic Lab environment (`.venv`, with the `morphometrics` group) | about 7 GB |
| Cellpose-SAM weights (downloaded at the first segmentation) | about 1–2 GB |
| CLIP ViT-g-14 weights (downloaded at the first joint embedding) | about 5 GB |

## Step 1: Agentic Lab's environment

[uv](https://docs.astral.sh/uv/) installs Python and every package at the versions in `uv.lock`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv itself, once per machine
cd Agentic_lab_public
uv sync                                             # builds .venv (Python 3.13) from uv.lock
cp .env.example src/utils/.env                      # optional: API keys, limits (see the file)
uv run pytest -q                                    # unit tests: no GPU, no network, about 2 min
```

`uv sync` installs two dependency groups along with the core: `dev` (pytest) and `morphometrics`
(Cellpose, PyTorch, OpenCLIP, scanpy; several GB). Without image analysis,
`uv sync --no-group morphometrics` is much smaller; the segmentation and embedding skills then
report that their packages are missing.

## Step 2: the local model server

### 2a. Install vLLM

```bash
uv venv ~/vllm-env --python 3.12
source ~/vllm-env/bin/activate
uv pip install vllm==0.32.0 --torch-backend=auto    # the version used for the manuscript
```

### 2b. Download the model

```bash
hf download Qwen/Qwen3.8-27B-FP8 --local-dir /path/to/Qwen3.8-27B-FP8    # 29 GB
```

(`hf` comes with `huggingface_hub`, which vLLM installs. Without this step, vLLM downloads the
model into the Hugging Face cache at its first start.)

### 2c. Start the server

```bash
source ~/vllm-env/bin/activate
cd Agentic_lab_public
MODEL=/path/to/Qwen3.8-27B-FP8 ./serve_model.sh           # one GPU
MODEL=/path/to/Qwen3.8-27B-FP8 TP=N ./serve_model.sh      # or split over N GPUs
```

To keep it running after the terminal closes, start it in tmux:
`tmux new -d -s model-server "MODEL=/path/to/Qwen3.8-27B-FP8 ./serve_model.sh 2>&1 | tee serve.log"`.
The first start takes several minutes (loading the weights, compiling kernels, capturing CUDA
graphs). The server is ready when

```bash
curl -s http://127.0.0.1:8000/v1/models        # lists "qwen3.8-27b"
```

**Less GPU memory than required: CPU offloading.** `CPU_OFFLOAD_GB` keeps that many GiB of the
weights *per GPU* in CPU memory (RAM) instead of GPU memory (vLLM's `--cpu-offload-gb`); each GiB
offloaded frees about one GiB on each GPU for the rest of the model and its KV cache. Set it to
roughly the shortfall, and lower `MAX_LEN` as well if needed:

```bash
MODEL=/path/to/Qwen3.8-27B-FP8 CPU_OFFLOAD_GB=12 ./serve_model.sh
```

The offloaded weights cross the CPU-GPU link for every generated token, so each token takes at least
(GiB offloaded) / (link bandwidth): generation becomes tens of times slower than with the whole model
on the GPU, and a short question with one tool call can take minutes. Offloading is enough to try the system;
the longer tasks and the live tests need the model in GPU memory. The RAM must hold the offloaded
part on top of the usual requirement.

`serve_model.sh` applies the settings used for the manuscript: the model's vision input on (up to
12 images per request), a 65,536-token context, an FP8 KV cache, multi-token-prediction
speculative decoding, thinking off unless a request turns it on, and, for requests that send no
sampling parameters, the model card's non-thinking settings (temperature 0.7, top_p 0.8, top_k 20,
presence penalty 1.5). MolAgent always sends its own (the presets in `models.yaml`). The header of
the script lists every setting.

### 2d. Check the agent end to end

```bash
cd Agentic_lab_public/src
uv run python -m runtime.providers                     # roles and providers from models.yaml
uv run python -m runtime.cli "In one sentence: which protocols are in the lab's library?"
```

Tool calls are printed as they run; the answer follows.

## Step 3 (optional): other servers and cloud models

All models are defined in `models.yaml`; keys go in `src/utils/.env` (copied from `.env.example`).

- **The server on another machine**: set `LOCAL_LLM_BASE_URL=http://<host>:8000/v1` in
  `src/utils/.env`, or forward the port (`ssh -N -L 8000:127.0.0.1:8000 <host>`).
- **Another OpenAI-compatible server** (SGLang, llama.cpp, ...): serve the model under the name
  `qwen3.8-27b` with tool calling on, or add the model to the `local` provider in `models.yaml`.
- **Cloud models**: set the provider's key (for example `ANTHROPIC_API_KEY`) and change the role's
  line under `use:`, for example `agent: anthropic:claude-sonnet-5-5`. The `vision` role needs a
  model that accepts images. `uv run python -m runtime.providers` shows which providers are ready.
- **Schematics in reports** (`generate_figure`, optional) use the `image` role, an OpenAI or Google
  image model, and need that provider's key.

## Step 4: the end-to-end tests on the local model

```bash
AGENTIC_LAB_LIVE=1 uv run pytest tests/test_live.py -v -s
```

They run the manuscript's tasks on the real model (MANUAL.md, section 6), on temporary copies of
the skills and protocols, so they never change the package's own files. They need the model server,
network access for the literature tests and the `morphometrics` group.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `curl` gets no answer, or the agent reports a connection error | The server is not running or is still loading; read its log |
| CUDA out of memory while vLLM starts | Lower `MAX_LEN` (e.g. 32768) or `MAX_IMAGES`, set `MTP=0`, split the model over more GPUs (`TP=`), or keep part of the weights in RAM (`CPU_OFFLOAD_GB=`, step 2c) |
| CUDA out of memory in Cellpose | Lower `GPU_UTIL` (e.g. 0.80) so more memory stays free, or segment on the CPU (`segment.py --cpu`) |
| The first start fails while compiling kernels (FlashInfer) | Install `ninja` and a CUDA compiler (`nvcc`) of the same CUDA version as vLLM's PyTorch (`python -c "import torch; print(torch.version.cuda)"`) in the vLLM environment, and set `CUDA_HOME` to that toolkit |
| An FP8 KV cache is not supported on the GPU | `KV_DTYPE=auto` (needs more memory: lower `MAX_LEN`) |
| Several GPUs: start hangs, or NCCL errors | On GPUs without peer-to-peer access, `export NCCL_P2P_DISABLE=1` before starting |
| A search source says "not configured" | It needs a key in `src/utils/.env` (see `.env.example`); the agent uses another source meanwhile |
| A request ends at its tool budget | Raise `AGENTIC_LAB_MAX_TOOL_CALLS` (default 40) for large jobs |
