# Environment setup

Tested on Linux with one 48 GB NVIDIA GPU, a driver that supports CUDA 12.x, and Python 3.10 managed by
[uv](https://docs.astral.sh/uv/).

## 1. NeMo (AI4Bharat fork) and the model

```bash
git clone -b nemo-v2 https://github.com/AI4Bharat/NeMo.git          # NeMo 1.23.0rc0 + multi-softmax support
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -c requirements/constraints.txt -e "NeMo[asr]"
uv pip install -c requirements/constraints.txt cuda-python==12.4.0 jiwer pyarrow soundfile
cp scripts/finetune_fast.py NeMo/examples/asr/                      # it imports speech_to_text_finetune.py
```

Put `indicconformer_stt_multi_hybrid_rnnt_600m.nemo` in `models/`. It comes from the
[IndicConformer release](https://github.com/AI4Bharat/IndicConformerASR).

## 2. Fixes this setup needed

Each one fixed a real crash.

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: pkg_resources` | `setuptools<70` (in `constraints.txt`) |
| Segfault in numba `ensure_context` when the RNNT loss starts | use the cuda-python binding: `export NUMBA_CUDA_USE_NVIDIA_BINDING=1` (needs `cuda-python`) |
| `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` | the system CUDA emits newer PTX than the driver accepts; use the CUDA 12.4 NVVM from pip, see below |
| `KeyError: torch.bfloat16` in the RNNT loss | `patches/nemo_rnnt_bf16.patch`: numba cannot take bf16, so the loss upcasts to fp32 |
| `limit_val_batches` "not in struct" | keys that are not in the base config need a `+` prefix in Hydra (`+trainer.limit_val_batches=5`) |
| DDP "unused parameters" error | multi-softmax leaves the other language heads unused: run on one GPU with `trainer.strategy=auto` |

### CUDA 12.4 NVVM for numba

```bash
NV=$(python -c "import nvidia.cuda_nvcc, os; print(os.path.dirname(nvidia.cuda_nvcc.__file__))")
ln -sf libnvvm.so "$NV/nvvm/lib64/libnvvm.so.4"
cat >> .venv/bin/activate <<EOF
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export CUDA_HOME=$NV
EOF
```

### bf16 patch

```bash
git -C NeMo apply ../patches/nemo_rnnt_bf16.patch
```

## 3. Check it works

```bash
bash scripts/run_finetune.sh trial      # 20 steps + 5 validation batches
```

On one 48 GB GPU with 12 of 24 layers frozen:

- **Batch size 16:** about 15 GB of GPU memory.
- **Batch size 32:** about 30 GB, and about 12 minutes per epoch on 124 h.
