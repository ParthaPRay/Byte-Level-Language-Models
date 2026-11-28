# Beyond Tokenization: A Multidimensional Reliability Assessment of Byte-Level Language Models

**Partha Pratim Ray**  
Sikkim University, India

This repository contains the [Python export of the research notebook](./byte_language_model_reliability_publication.py). It evaluates whether **masked left padding can change a model’s answer when the focal prompt and candidate answers are identical**, and whether stable scores under text corruption help preserve correct answers. The benchmark uses synthetic maintenance records in English, Bengali, Hindi, and Spanish.

The executed Colab notebook contains embedded outputs and exceeds GitHub’s 25 MiB per-file browser upload limit. The repository distributes the Python source, which regenerates the figures, tables, and research archive. [GitHub file-upload limits](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)

## Experiments

| Experiment | What is measured |
|---|---|
| Padding and batching | Compare unpadded singleton scores with repeated calls, equal-length batches, ten explicit left-padding lengths, and mixed-length batches with the focal prompt in either position. Report total variation (TV), top-label flips, decision margins, and execution failures. |
| Input corruption | Introduce key typos and Unicode separator changes. Report clean and corrupted accuracy, score drift, calibration, and correct-to-wrong and wrong-to-correct transitions. Rotate answer choices and check clean copy and lookup performance. |
| Inference costs | Compare external input lengths, GPU memory use, and scoring times under a common FP32 singleton workload. Record model revisions and execution backends. |

The primary endpoint is the paired **Bolmo‑1B minus OLMo 2‑1B difference in mean TV at +128 masked left-pad input IDs**, relative to each model’s unpadded singleton. Bootstrap intervals resample base records and keep their four language renderings together. The analysis includes paired sign-flip tests, Holm correction for four planned secondary padding contrasts, and sensitivity bounds for failed probes.

## Model tracks

| Track | Checkpoints |
|---|---|
| Primary comparison | [Bolmo‑1B](https://huggingface.co/allenai/Bolmo-1B) and its [OLMo 2‑1B parent](https://huggingface.co/allenai/OLMo-2-0425-1B) |
| Subword references | [Qwen2.5‑1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) and [SmolLM2‑1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B) |
| Optional independent byte architecture | [BLT Transformers conversion](https://huggingface.co/itazap/blt-1b-hf), with a 22 GiB free GPU memory guard |
| Optional 7B scale comparison | [Bolmo‑7B](https://huggingface.co/allenai/Bolmo-7B) and [Olmo 3‑7B](https://huggingface.co/allenai/Olmo-3-1025-7B), with a 36 GiB free GPU memory guard per checkpoint |

## Run in Google Colab

1. Create a [Colab notebook](https://colab.research.google.com/) and select a GPU under **Runtime → Change runtime type**. The main pilot targets a T4-class GPU. The optional large checkpoints require more memory.
2. Install the dependencies in a code cell. The install line is commented out in the Python export.

   ~~~python
   %pip -q install "transformers==4.57.3" "accelerate>=1.10,<2" "xlstm==2.0.4" "mlstm-kernels>=2.0,<3" "datasets>=3.5,<5" "rapidfuzz>=3.9,<4" "regex>=2024.11" "scipy>=1.11" "tqdm>=4.66" pyarrow pillow
   ~~~

   If Colab asks you to restart the runtime after installation, restart it before continuing.

3. Upload [byte_language_model_reliability_publication.py](./byte_language_model_reliability_publication.py) through the **Files** pane. For the default pilot, run:

   ~~~python
   %run /content/byte_language_model_reliability_publication.py
   ~~~

4. To change the run, edit the settings in **Cell 02** of the Python file before execution. Use **Cell 03** to pin checkpoint revisions when reproducing a recorded run.

   | Setting | Purpose |
   |---|---|
   | `PROFILE = "pilot"` | Default run with 848 scoring prompts per completed model plus padding probes |
   | `PROFILE = "study"` | Held-out run with 6,444 scoring prompts per completed model plus padding probes and a distinct generator seed |
   | `BLT_TRACK = "auto"` | Enable BLT on GPUs with at least 24 GiB total memory, subject to the free-memory guard |
   | `INCLUDE_7B_PAIR = True` | Enable the optional 7B comparison |
   | `BOLMO_BACKEND` | Select automatic backend detection, native xLSTM, or Triton xLSTM |
   | `SAVE_DIR` | Output and cache location. The default is `/content/byte_reliability_publication`. |

The first run downloads model checkpoints. The script loads one model at a time and reuses compatible per-model caches. To keep caches across Colab sessions, set `SAVE_DIR` to a location on mounted Google Drive. For a large run, set `DISPLAY_FULL_TABLES20` or `DISPLAY_RAW_TABLES20` to `False` in **Cell 20** if table rendering is slow. The corresponding files are still exported.

## Outputs and reproducibility

**Cell 20** collects the figures and tables, builds the ZIP archive, and initiates the Colab browser download after the configured checks pass. The archive path is printed at the end. Keep the runtime connected until the download completes.

| Artifact | Contents |
|---|---|
| `raw/` | Generated prompts, predictions, and padding probes in CSV and JSONL |
| `final_tables/` | Expanded statistical and diagnostic tables |
| `enhanced_results/` | Collected supplementary figures and tables, including 600-DPI PNGs and PDF figures |
| `audits/` and `metadata/` | File validation, data dictionaries, package versions, and runtime details |
| `manifest.json`, `file_inventory.csv`, and `SHA256SUMS.txt` | Run settings, artifact inventory, and integrity hashes |

For replication, retain the Git commit, `manifest.json`, model revision SHAs, and output archive. The pilot provides exploratory estimates. Interpret padding effects for the checkpoint, backend, precision, and hardware tested. If either primary model fails the clean-task competency gate, treat task-level corruption claims as exploratory.

## Citation

~~~bibtex
@misc{ray2026byte,
  author       = {Ray, Partha Pratim},
  title        = {Beyond Tokenization: A Multidimensional Reliability Assessment
                  of Byte-Level Language Models},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/ParthaPRay/Byte-Level-Language-Models}
}
~~~

## Background reading

- [Bolmo: Byteifying the Next Generation of Language Models](https://arxiv.org/abs/2512.15586)
- [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871)
