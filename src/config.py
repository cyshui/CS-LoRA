from dataclasses import dataclass, field
from typing import Optional

@dataclass
class RIQAConfig:
    model_name_or_path: str = field(default="",
                                    metadata={"help": "HF name, or path to pre-trained model. Must be set by the user."})
    checkpoint: Optional[str] = field(default=None,
                                      metadata={"help": "If not None, then for training: train from checkpoint; For eval: checkpoint to eval."})
    gate_checkpoint: Optional[str] = field(default=None,
                                           metadata={"help": "Optional separate gate checkpoint directory. If unset, reuse checkpoint/output directory."})
    output: Optional[str] = field(default=None,
                                  metadata={"help": "If not None, then for training: output location; For eval: save eval metrics."})

    eval_device: str = field(default='cuda')
    seed: int = field(default=42, metadata={"help": "Random seed for reproducibility"})
    deterministic: bool = field(
        default=True,
        metadata={"help": "Enable deterministic behavior (may reduce speed). Use --no_deterministic to disable."},
    )

    train_batch_size: int = field(default=8)
    test_batch_size: int = field(default=16)
    train_workers: int = field(default=16)
    test_workers: int = field(default=8)
    gate_feature_source: str = field(
        default="no_lora,shared_only,qwen3_vl_embedding_2b,scnn",
        metadata={"help": "Gate training feature source list. Default trains all four: no_lora,shared_only,qwen3_vl_embedding_2b,scnn."},
    )
    gate_eval_source: str = field(
        default="shared_only",
        metadata={"help": "Gate feature source used at eval. Choices: no_lora|shared_only|qwen3_vl_embedding_2b|scnn."},
    )
    eval_route: str = field(
        default="softmax",
        metadata={
            "help": "Eval routing mode for continual methods. Choices: oracle|shared_only|top1|softmax|momentum_softmax|kg|i_kg|d_kg|scnn_kg|qwen_eb_kg|score_softmax|i_score_softmax|d_score_softmax."
        },
    )
    oracle_task_idx: Optional[int] = field(
        default=None,
        metadata={"help": "Oracle routing task index for gated continual eval."},
    )
    momentum_softmax_beta: float = field(
        default=0.9,
        metadata={"help": "EMA decay used by momentum_softmax eval routing."},
    )
    epochs: int = field(default=3)
    lr: float = field(default=1e-4)
    vit_lr: Optional[float] = field(default=1e-5, metadata={"help": "Learning rate for parameters whose names contain `visual`"})
    gate_lr: float = field(default=1e-4, metadata={"help": "Learning rate for gate-related parameters"})
    lr_scheduler: str = field(
        default="cosine",
        metadata={"help": "Learning-rate scheduler. Choices: constant|cosine."},
    )
    warmup_ratio: float = field(
        default=0.05,
        metadata={"help": "Warmup ratio passed directly to transformers TrainingArguments."},
    )
    stage1_epochs: Optional[int] = field(default=2, metadata={"help": "Epochs for stage1 shared training in cs_lora"})
    stage1_task0_epochs: Optional[int] = field(default=3, metadata={"help": "Override stage1 epochs for the first task (cl_task_idx==0). Falls back to stage1_epochs if None."})
    stage2_epochs: Optional[int] = field(default=2, metadata={"help": "Epochs for stage2 specific training in cs_lora"})
    gate_epochs: Optional[int] = field(default=15, metadata={"help": "Epochs for stage3 gate training in cs_lora"})
    grad_accum: int = field(default=1)
    gradient_checkpointing: bool = field(default=True, metadata={"help": "--no_gradient_checkpointing to disable"})
    vit_gradient_checkpointing: bool = field(default=True, metadata={"help": "Enable gradient checkpointing for ViT/vision modules"})

    max_pixels: Optional[int] = field(
        default=262144,
        metadata={"help": "If set, override vision processor max_pixels to control image token budget."},
    )

    use_lora: bool = field(default=True, metadata={"help": "Enable LoRA training for the backbone"})
    lora_r: int = field(default=128)
    shared_lora_r: Optional[int] = field(
        default=128,
        metadata={"help": "Shared LoRA rank for cs_lora."},
    )
    task_lora_r: Optional[int] = field(
        default=128,
        metadata={"help": "Task specific LoRA rank for cs_lora."},
    )
    lora_scaling: float = field(default=2.0, metadata={"help": "LoRA scaling factor applied directly to LoRA delta"})
    target_modules: Optional[str] = field(
        # default="all-linear",
        default=r".*(q_proj|v_proj|k_proj|attn\.qkv|attn\.proj|visual\.merger\.linear_fc[12]|visual\.deepstack_merger_list\.\d+\.linear_fc[12])$",
        metadata={"help": "Regex for target module names, or use 'all-linear' to apply LoRA to every nn.Linear layer."},
    )

    cl_task_idx: int = field(default=0, metadata={"help": "Continuous-learning stage index. Stage 0 trains the first adapter/head."})
    cl_method: str = field(
        default="single",
        metadata={
            "help": (
                "Continual-learning method preset. "
                "Choices: single,cl_single,cl_er,cl_multi,cl_multi_o,cl_multi_sd,"
                "cl_singlemr_kg,cl_singlemr_lwf_kg,cl_mutimr_kg,cs_lora,cs_lora_lwf,joint_learning."
            )
        },
    )
    adapter_strategy: str = field(
        default="multi",
        metadata={"help": "Adapter strategy. Choices: single|multi. Usually auto-resolved from cl_method."},
    )
    use_gate: bool = field(
        default=True,
        metadata={"help": "Enable dynamic gate for multi-adapter fusion. Usually auto-resolved from cl_method."},
    )
    freeze_prev_adapters: bool = field(
        default=True,
        metadata={"help": "Freeze previously trained adapters and train current adapter only when enabled"},
    )
    train_adapter: bool = field(
        default=True,
        metadata={"help": "If true, train LoRA A/B for the current adapter; if false, freeze all LoRA A/B params"},
    )

    # Replay + continual objectives.
    replay_sources: Optional[str] = field(
        default=None,
        metadata={
            "help": "Replay source spec: result_json|source_json;result_json|source_json..."
        },
    )
    replay_total_len: int = field(
        default=400,
        metadata={"help": "Total replay size cap; samples are split evenly across replay sources"},
    )
    sd_alpha_init: float = field(default=1.0, metadata={"help": "Initial value of learnable LoRA magnitudes in cl_multi_sd"})
    kg_json: Optional[str] = field(
        default=None,
        metadata={"help": "Path to fixed KG probability json. If unset, eval will try data/<dataset>/kg_probs.json automatically."},
    )
    kg_target_task_order: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Comma-separated dataset names to keep from KG probabilities. "
                "Weights are aligned to the KG/checkpoint task order and other tasks are zeroed."
            )
        },
    )
    lambda_lwf: float = field(
        default=0.1,
        metadata={"help": "Weight for the LwF distillation term in cl_singlemr_lwf_kg and cs_lora_lwf."},
    )
    lambda_distill: float = field(
        default=0.5,
        metadata={"help": "Weight for stage1 distillation loss in cs_lora"},
    )
    current_task_distill_sources: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Offline teacher predictions for current-task stage1 distillation in cs_lora_lwf. "
                "Format: pred_json|source_json;pred_json|source_json;... or embedded replay_source.json;..."
            )
        },
    )
    stage1_replay_batch_size: int = field(
        default=4,
        metadata={"help": "Per-replay-task batch size used by stage1 replay loaders in cs_lora"},
    )
    enable_stage1_distill: bool = field(
        default=True,
        metadata={"help": "Enable replay distillation during stage1 shared training in cs_lora"},
    )
    distill_use_mse: bool = field(
        default=True,
        metadata={"help": "Use MSE instead of PLCCFidelityLoss for stage1 distillation in cs_lora"},
    )
    cs_lora_lwf_distill_use_mse: bool = field(
        default=True,
        metadata={"help": "Use MSE instead of PLCCFidelityLoss for stage1 distillation in cs_lora_lwf. Overrides distill_use_mse for the cs_lora_lwf method only."},
    )
    enable_stage2_specific: bool = field(
        default=True,
        metadata={"help": "Enable stage2 specific training in cs_lora"},
    )
    enable_gate_stage: bool = field(
        default=True,
        metadata={"help": "Enable stage3 gate training in cs_lora"},
    )
    gate_balance_current_to_replay: bool = field(
        default=True,
        metadata={"help": "For gate training, randomly subsample current-task data to match the average replay size per historical task when replay exists."},
    )

    hidden_size: Optional[int] = field(default=None, metadata={"help": "keep =None, extracted from backbone"})
    padding_side: Optional[str] = field(default=None, metadata={
            "help": "Force padding side to use for tokenization and batching (if =None, then extracted from processor).",
            "choices": ["right", "left"]
        }
    )
