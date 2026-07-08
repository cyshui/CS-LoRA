# Common-Specific Adaptation for Continual Blind Image Quality Assessment (CS-LoRA)

## Abstract
Blind image quality assessment (BIQA) is increasingly required to assess and optimize evolving visual applications, ranging from camera photography to computer-generated content, where new distortion patterns and quality criteria may emerge sequentially. This raises a continual learning challenge: BIQA models need to acquire new quality knowledge while avoiding catastrophic forgetting. The key difficulty is to learn common quality-aware representations across visual subpopulations while preserving their task-specific characteristics. To this end, we propose Common-Specific Low-Rank Adaptation (CS-LoRA), a continual learning method tailored for BIQA. For each new task, CS-LoRA first updates a common LoRA with current-task data and, when available, a limited memory buffer, while using distillation to maintain compatibility with frozen task-specific LoRAs from previous tasks. It then learns a new task-specific LoRA while keeping the common LoRA unchanged, after which the learned LoRA is fixed for future tasks to preserve task-specific knowledge. During inference, prototype-based or learned gating adaptively combines task-specific LoRAs with the common LoRA for task-agnostic quality prediction. Experiments show that CS-LoRA effectively promotes common knowledge sharing while preserving task-specific characteristics, achieving a favorable plasticity-stability trade-off.

<p align="center">
  <img src="assets/cs-lora_method.png" alt="CS-LoRA method overview" width="95%">
</p>

## Method Overview

| Method | Description |
| --- | --- |
| `single`（SL） | Trains each dataset independently with one LoRA adapter over the full `target_modules` set. |
| `cl_single` (SA) | Chained single-adapter training. Each new dataset continues from the previous dataset checkpoint without replay. |
| `cl_er` (ER) | Chained single adapter with experience replay. It reuses an offline replay buffer and trains current/replay samples with the same supervised objective. |
| `cl_multi` (ML) | Multi-adapter continual learning. Each task owns one adapter, and previous adapters are frozen. |
| `cl_multi_o` (O-LoRA) | `cl_multi` with an adapter orthogonality constraint. |
| `cl_multi_sd` (SD-LoRA) | `cl_multi` with learnable LoRA scaling. |
| `cl_singlemr_kg` | Single LoRA backbone with multiple regression heads and KG probability fusion. |
| `cl_singlemr_lwf_kg` (LwF-KG) | `cl_singlemr_kg` with LwF distillation. |
| `cl_mutimr_kg` (TSL-IQA) | Multiple LoRA adapters, multiple regression heads, and KG probability fusion. |
| `cs_lora` (CS-LoRA<sup>ER</sup>) | Common-Specific LoRA: two-stage shared-specific continual learning plus independent gate training. |
| `cs_lora_lwf` (CS-LoRA<sup>ER</sup>) | Replay-free LwF version of `cs_lora`: stage 1 distills historical routes on current samples, does not train a gate, and mainly relies on shared/oracle/external KG routing at inference time. |
| `joint_learning` （JL） | Merges multiple training sets and trains them jointly in one run. |

## Overall Performance

Overall performance comparison after completing the continual IQA task sequence:

| Method | mSRCC | mPI | mSI | mPSI |
| --- | ---: | ---: | ---: | ---: |
| SA | 0.687 | 0.867 | 0.857 | 0.862 |
| ML | 0.681 | 0.870 | 0.854 | 0.862 |
| O-LoRA | 0.677 | 0.868 | 0.856 | 0.862 |
| SD-LoRA | 0.673 | **0.873** | 0.850 | 0.862 |
| LwF-KG | 0.772 | 0.820 | 0.945 | 0.883 |
| TSL-IQA | 0.798 | 0.819 | 0.979 | 0.899 |
| CS-LoRA<sup>RF</sup> | 0.817 | 0.838 | 0.975 | 0.907 |
| ER | 0.837 | 0.862 | 0.971 | 0.916 |
| CS-LoRA<sup>ER</sup> | **0.856** | 0.865 | **0.984** | **0.924** |

## Usage

### 1. Environment Setup

Use Python 3.10+ in an isolated environment that matches your PyTorch/CUDA setup. Install PyTorch for your machine first, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

### 2. Customize Local Paths

Model paths are intentionally left blank in the code. Set them for your own machine before running training, evaluation, or KG preprocessing:

- Main Qwen-VL model: pass `--model_name_or_path /path/to/Qwen3-VL-4B-Instruct` to `train.py`, `eval.py`, and `scripts/train_eval.py`.
- KG preprocessing with Qwen-VL: set `QWEN_VL_MODEL=/path/to/Qwen3-VL-4B-Instruct` before running `scripts/run_kg.sh`.
- Qwen-Embedding KG or gate features: set `QWEN_EMBEDDING_MODEL=/path/to/Qwen3-VL-Embedding-2B`.
- SCNN KG uses `pretrained_scnn/scnn.pkl` by default. Replace this file or pass the relevant script argument if your weights are elsewhere.

Dataset JSON files use relative image paths such as `../data/...` by default. Adjust the `images` field in each JSON file if your image datasets are stored somewhere else.

### 3. Prepare Data

Batch scripts read data from `data/<dataset>/train.json` and `data/<dataset>/test.json` by default. Each record must contain at least `messages`, `images`, and `label`:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Can you rate the quality of this picture?\n<image>"
    }
  ],
  "images": ["../data/example_dataset/images/example.jpg"],
  "label": 0.75
}
```

Recommended directory layout:

```text
data/
├── koniq/
│   ├── train.json
│   └── test.json
├── kadid/
│   ├── train.json
│   └── test.json
└── ...
```

Image paths in `images` must be accessible on the runtime machine. Datasets used only for testing may provide only `test.json`.

### 4. Generate Descriptions and KG Probabilities

Run the full preprocessing pipeline:

```bash
QWEN_VL_MODEL=/path/to/Qwen3-VL-4B-Instruct \
QWEN_EMBEDDING_MODEL=/path/to/Qwen3-VL-Embedding-2B \
bash scripts/run_kg.sh
```

The script runs the following steps in order:

1. `kg/describe_quality.py`: generates quality descriptions.
2. `kg/kg.py`: generates visual-token KG.
3. `kg/d_kg.py`: generates KG from descriptions.
4. `kg/i_kg.py`: generates KG from VLM hidden-state mean pooling over images and fixed questions.
5. `kg/qwen_eb_kg.py`: generates Qwen-Embedding KG.
6. `kg/scnn_kg.py`: generates SCNN KG.

Description files are written back to the original data directories:

```text
data/<dataset>/train_description.json
data/<dataset>/test_description.json
```

KG probabilities are also written back to the original data directories:

```text
data/<dataset>/kg_probs.json
data/<dataset>/d_kg_probs.json
data/<dataset>/i_kg_probs.json
data/<dataset>/qwen_eb_kg_probs.json
data/<dataset>/scnn_kg_probs.json
```

Features, cluster centers, and run metadata are cached in:

```text
kg_outputs/
├── kg_qwen3_outputs/
├── kg_description_outputs/
├── kg_image_outputs/
└── kg_embedding_outputs/
```

Common KG arguments:

- `--mode fit|infer|all`: only fit cluster centers, only run inference, or do both.
- `--reference_datasets`: datasets used to fit cluster centers for each task.
- `--test_datasets`: datasets that need KG probabilities.
- `--num_cluster`: number of cluster centers per reference task.
- `--softmin_scale`: scale factor for converting distances into probabilities.
- `--force_fit`: ignore existing clustering results and fit again.
- `--no_reuse_features`: do not reuse existing feature caches.

### 5. Single Training and Evaluation Run

To debug a new configuration, run one continual stage directly:

```bash
python train.py \
  --use_lora \
  --model_name_or_path /path/to/Qwen3-VL-4B-Instruct \
  --cl_method cs_lora \
  --cl_task_idx 2 \
  --checkpoint /path/to/previous/checkpoint \
  --train_json data/pipal/train.json \
  --replay_sources /path/to/predictions.json\|/path/to/source.json \
  --output output/debug_cs_lora/pipal
```

Run `shared_only` evaluation for that checkpoint:

```bash
python eval.py \
  --use_lora \
  --model_name_or_path /path/to/Qwen3-VL-4B-Instruct \
  --cl_method cs_lora \
  --cl_task_idx 2 \
  --checkpoint output/debug_cs_lora/pipal \
  --test_json data/pipal/test.json \
  --eval_route shared_only \
  --output result/debug_cs_lora/pipal/pipal__shared_only
```

Oracle routing also requires the historical task index of the test samples:

```bash
python eval.py \
  --use_lora \
  --model_name_or_path /path/to/Qwen3-VL-4B-Instruct \
  --cl_method cs_lora \
  --cl_task_idx 2 \
  --checkpoint output/debug_cs_lora/pipal \
  --test_json data/kadid/test.json \
  --eval_route oracle \
  --oracle_task_idx 1 \
  --output result/debug_cs_lora/pipal/kadid__oracle
```

## Common Configuration

General continual learning arguments:

- `cl_method`
- `cl_task_idx`
- `target_modules`
- `lr_scheduler`
- `warmup_ratio`
- `replay_sources`
- `replay_total_len`

Note: `target_modules` matches module names with regular expressions by default. Passing `all-linear` injects LoRA into all `nn.Linear` modules in the model.

Key `cs_lora` (Common-Specific LoRA) arguments:

- `stage1_replay_batch_size`
- `stage1_epochs`
- `stage2_epochs`
- `gate_epochs`
- `stage1_lr`
- `stage2_lr`
- `gate_lr`
- `enable_stage1_distill`
- `distill_use_mse`
- `enable_stage2_specific`
- `enable_gate_stage`
- `gate_balance_current_to_replay`
- `eval_route`
- `oracle_task_idx`

Note: `train.py` parses arguments with `transformers.HfArgumentParser` and calls `transformers.Trainer.train()`. If `stage1_lr` / `stage2_lr` are not set explicitly, they fall back to `lr`.

By default, the stage 1 distillation branch uses `MSELoss`. When `distill_use_mse=false`, it switches back to `PLCCFidelityLoss`. In `scripts/train_eval.py`, this can be enabled with the experiment-name token `disfid`, for example `cs_lora_r400_disfid`.

## Inference Strategies (`cs_lora`)

| Route | Description |
| --- | --- |
| `shared_only` | Uses only the shared LoRA. |
| `oracle` | Forces the corresponding task-specific LoRA through `oracle_task_idx`. |
| `top1` / `softmax` / `momentum_softmax` | Uses the gate to predict a task and select or weight specific LoRA branches. |
| `average` / `sum` | Applies fixed aggregation over task branches. |
| `kg` / `i_kg` / `d_kg` | Reads visual, image mean-pooling, and description KG probabilities. |
| `scnn_kg` / `qwen_eb_kg` | Reads KG probabilities generated from independent image embeddings. |
| `score_softmax` / `i_score_softmax` / `d_score_softmax` | Uses the corresponding KG information for score-level softmax fusion. |

## Batch Training and Inference

### Python Orchestration Entry Point

`scripts/train_eval.py` trains stages in the order of `--train_datasets`, then runs batched inference over `--test_datasets` after each stage. For example, to run only `cs_lora`:

```bash
python scripts/train_eval.py \
  --model_name_or_path /path/to/Qwen3-VL-4B-Instruct \
  --methods cs_lora \
  --train_datasets koniq kadid pipal agiqa \
  --test_datasets koniq kadid pipal agiqa aigiqa20k livew spaq tid2013 bid csiq
```

This command interprets the task order as:

```text
task 0: koniq -> task 1: kadid -> task 2: pipal -> task 3: agiqa
```

Training checkpoints are saved to:

```text
output/<experiment>/<current_train_dataset>/
```

Inference results are saved to:

```text
result/<experiment>/<current_train_dataset>/<test_dataset>__<route>/
├── eval_test_metrics.json
└── eval_test_predictions.json
```

`cs_lora` automatically generates the applicable `shared_only`, `softmax`, `average`, `sum`, KG, score-softmax, and `oracle` route results depending on the stage. Not every stage or method has exactly the same set of routes.

Run multiple methods in one command:

```bash
python scripts/train_eval.py \
  --model_name_or_path /path/to/Qwen3-VL-4B-Instruct \
  --methods cl_single cl_er cs_lora joint_learning \
  --train_datasets koniq kadid pipal agiqa \
  --test_datasets koniq kadid pipal agiqa
```

### Shell Batch Entry Point

`scripts/train_eval.sh` contains the full experiment list and retries up to 3 times after an abnormal exit:

```bash
bash scripts/train_eval.sh
```

This entry point is intended for the full experiment matrix. For a small number of methods, prefer the Python entry point with `--methods`. To permanently change the full list, edit `methods=(...)` near the top of `scripts/train_eval.sh`.

### Experiment Names and Derived Variants

Common experiment names:

| Experiment name | Effect |
| --- | --- |
| `cs_lora_r<N>` | Sets the total replay buffer size to `N`. |
| `cs_lora_nodistill` | Disables stage 1 replay distillation. |
| `cs_lora_disfid` | Uses PLCC Fidelity loss for distillation instead of the default MSE. |
| `cs_lora_s<S>t<T>` | Sets the shared/task-specific LoRA ranks. |
| `cs_lora_nolora` | Uses no-LoRA gate features for eval-only inference. |
| `cs_lora_qwenembedding` | Uses Qwen embedding gate features for eval-only inference. |
| `cs_lora_scnn` | Uses SCNN gate features for eval-only inference. |
| `cs_lora_order2`-`cs_lora_order6` | Uses preset continual task orders. |

Tokens can be combined, for example:

```text
cs_lora_r1000_nodistill_s128t16_qwenembedding_order2
```

Experiments with `order1`-`order6` tokens use preset task orders defined in the code and override the normal `--train_datasets` order from the command line.

## Results and Analysis Tools

Common summary command:

```bash
bash scripts/analyze.sh
```

By default, this runs all analysis scripts and generates tables. Analysis results are saved to `analyze_data/`, and tables are saved to `tables/`.

Main analysis scripts in `tools/`:

- `tools/build_result_table.py`: aggregates `result/<method>/<train>/<test>/eval_test_metrics.json` into PLCC/SRCC tables. The default aggregation currently covers `shared_only`, `kg`, and `oracle`.
- `tools/table_build.sh`: calls `build_result_table.py` in batch, generates tables for all methods under `result/`, and merges them.
- `tools/compute_cl_metrics.py`: computes continual learning metrics, including `mSRCC`, `mPLCC`, external mSRCC/mPLCC, `mPI`, `mSI`, and `mPSI`, and writes a Markdown comparison report. It uses `shared_only` by default, and also supports `--eval-modes shared_only kg oracle`.
- `tools/analyze_cl_shared_specific_agiqa_probs.py`: reads final-stage prediction files and summarizes the mean probabilities and argmax distribution from `gate_softmax` or `route_class_weights`, useful for analyzing gate/KG/oracle routing preferences.
- `tools/analyze_data_kg_classification.py`: analyzes KG probability distributions and classification tendencies in `data/*/*_kg_probs.json`.
