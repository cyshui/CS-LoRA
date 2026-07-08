from typing import Any, Dict, List

import torch
from PIL.Image import Image as PILImage

class RIQACollatorBase:
    def __init__(self, cfg, processor):
        assert cfg.padding_side in ('right', 'left')
        self.cfg = cfg
        self.processor = processor

    @staticmethod
    def _text_to_messages(text: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": text},
                ],
            }
        ]

    def _get_batch_data(self, batch):
        images: List[PILImage] = [item['image'] for item in batch]
        messages_list: List[List[Dict[str, Any]]] = []
        for item in batch:
            if 'messages' in item:
                messages_list.append(item['messages'])
            else:
                messages_list.append(self._text_to_messages(str(item.get('text', ''))))
        target_vals: List[float] = [float(item['target_val']) for item in batch]
        gt_scores: List[float] = [float(item.get('gt_score', item['target_val'])) for item in batch]
        replay_scores: List[float] = [
            float(item['replay_score']) if item.get('replay_score', None) is not None else float('nan')
            for item in batch
        ]
        sample_types: List[int] = [
            1 if str(item.get('sample_type', 'replay' if item.get('is_replay', False) else 'current')).lower() == 'replay' else 0
            for item in batch
        ]
        replay_flags: List[bool] = [bool(item.get('is_replay', False)) for item in batch]
        task_indices: List[int] = [int(item.get('task_idx', getattr(self.cfg, 'cl_task_idx', 0))) for item in batch]
        source_indices: List[int] = [int(item.get('source_idx', 0)) for item in batch]
        return images, messages_list, target_vals, gt_scores, replay_scores, sample_types, replay_flags, task_indices, source_indices

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        raise NotImplementedError


class QWENCollator(RIQACollatorBase):
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images, messages_list, target_vals, gt_scores, replay_scores, sample_types, replay_flags, task_indices, source_indices = self._get_batch_data(batch)

        prompts = [
            self.processor.apply_chat_template(messages, add_generation_prompt=True)
            for messages in messages_list
        ]

        model_inputs = self.processor(
            text=prompts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        model_inputs['target_vals'] = torch.tensor(target_vals, dtype=torch.float32)
        model_inputs['gt_scores'] = torch.tensor(gt_scores, dtype=torch.float32)
        model_inputs['replay_scores'] = torch.tensor(replay_scores, dtype=torch.float32)
        model_inputs['sample_types'] = torch.tensor(sample_types, dtype=torch.long)
        model_inputs['is_replay'] = torch.tensor(replay_flags, dtype=torch.bool)
        model_inputs['task_idx'] = torch.tensor(task_indices, dtype=torch.long)
        model_inputs['source_idx'] = torch.tensor(source_indices, dtype=torch.long)
        model_inputs['raw_batch'] = list(batch)

        return model_inputs

def make_collator(cfg, processor):
    if "qwen" in cfg.model_name_or_path.lower():
        riqa_collator = QWENCollator(cfg, processor)
    else:
        raise NotImplementedError

    return riqa_collator
