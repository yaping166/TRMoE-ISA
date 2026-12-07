import torch
import torch.nn.functional as F
from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer
from transformers.trainer_callback import TrainerCallback


class FFNMoEDataCollator(DataCollatorForSeq2Seq):

    def __call__(self, features, return_tensors=None):
        task_ids = torch.tensor([int(f["task_id"]) for f in features], dtype=torch.long)
        core_features = [
            {k: f[k] for k in ("input_ids", "attention_mask", "labels")}
            for f in features
        ]
        batch = super().__call__(core_features, return_tensors=return_tensors)
        batch["task_id"] = task_ids
        return batch


class BestModelSaver(TrainerCallback):
    def __init__(self, metric_name="eval_combined_f1"):
        self.metric_name = metric_name
        self.best_metric = float("-inf")
        self.best_state = None

    def on_evaluate(self, args, state, control, **kwargs):
        metrics = kwargs.get("metrics") or {}
        val = metrics.get(self.metric_name)
        if val is None or val <= self.best_metric:
            return
        self.best_metric = float(val)
        self.best_state = {
            k: v.detach().to("cpu", copy=True)
            for k, v in kwargs["model"].state_dict().items()
        }


class FFNMoEMultiTaskTrainer(Seq2SeqTrainer):

    def __init__(self, lambda_, **kwargs):
        super().__init__(**kwargs)
        self.lambda_ = float(lambda_)

    @staticmethod
    def task_balanced_lm_loss(logits, labels, task_ids):
        token_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(labels)
        token_mask = labels != -100
        task_ids = task_ids.to(labels.device).view(-1)
        task_losses = []
        for task_id in task_ids.unique(sorted=True):
            rows = task_ids == task_id
            t_loss = token_loss[rows][token_mask[rows]]
            if t_loss.numel() == 0:
                continue
            task_losses.append(t_loss.mean())
        if not task_losses:
            return token_loss.new_zeros(())
        return torch.stack(task_losses).mean()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        sep_raw = model._last_task_separation_loss
        lm_loss = self.task_balanced_lm_loss(
            outputs.logits, inputs["labels"], inputs["task_id"]
        )
        loss = lm_loss + self.lambda_ * sep_raw
        if return_outputs:
            return loss, outputs
        return loss