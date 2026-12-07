import copy

import torch
import torch.nn.functional as F
from torch import nn
from transformers import T5ForConditionalGeneration

from isa.dataset import TASK_NAMES, EXTRA_COLUMNS


class RouterMoEFFN(nn.Module):

    def __init__(self, original_ffn, num_experts, top_k, layer_name):
        super().__init__()
        self.layer_name = layer_name
        self.side = layer_name.split(".")[0]
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.layer_norm = copy.deepcopy(original_ffn.layer_norm)
        self.dropout = copy.deepcopy(original_ffn.dropout)
        self.experts = nn.ModuleList(
            [copy.deepcopy(original_ffn.DenseReluDense) for _ in range(self.num_experts)]
        )

    def compute_sparse_gate(self, gate_probs_fp32):
        topk_scores, topk_indices = torch.topk(gate_probs_fp32, k=self.top_k, dim=-1)
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        sparse_gate = torch.zeros_like(gate_probs_fp32)
        sparse_gate.scatter_(1, topk_indices, topk_scores)
        return topk_scores, topk_indices, sparse_gate

    def set_routing_context(self, sparse_gate, expert_rows):
        self._sparse_gate = sparse_gate
        self._expert_rows = expert_rows

    def forward(self, hidden_states):
        forwarded_states = self.layer_norm(hidden_states)

        moe_output = torch.zeros_like(forwarded_states)
        for expert_idx, expert in enumerate(self.experts):
            sample_indices = self._expert_rows[expert_idx]
            if sample_indices is None:
                continue
            expert_out = expert(forwarded_states[sample_indices])
            weights = self._sparse_gate[sample_indices, expert_idx].to(expert_out.dtype).view(-1, 1, 1)
            moe_output.index_add_(
                0, sample_indices, (weights * expert_out).to(moe_output.dtype)
            )

        return hidden_states + self.dropout(moe_output)


class FFNMoET5ForConditionalGeneration(nn.Module):

    def __init__(
        self,
        model_name,
        num_experts=5,
        encoder_moe_layers=None,
        decoder_moe_layers=None,
        task_embedding_dim=64,
        router_hidden_dim=1024,
        top_k=2,
        cosmax=0.4,
    ):
        super().__init__()
        self.cosmax = float(cosmax)
        self.base_model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.config = self.base_model.config
        self.generation_config = self.base_model.generation_config
        self.main_input_name = self.base_model.main_input_name

        self.num_experts = int(num_experts)
        self.num_tasks = len(TASK_NAMES)
        self.encoder_moe_layers = list(encoder_moe_layers or [])
        self.decoder_moe_layers = list(decoder_moe_layers or [])
        self._has_decoder_moe = len(self.decoder_moe_layers) > 0

        self._moe_layers: list[RouterMoEFFN] = []

        self.task_embedding = nn.Embedding(self.num_tasks, int(task_embedding_dim))
        self.task_gates = nn.ModuleList()

        for layer_idx in self.encoder_moe_layers:
            self._install_moe_layer(
                block=self.base_model.encoder.block[layer_idx],
                layer_name=f"encoder.{layer_idx}",
                top_k=top_k,
                task_embedding_dim=task_embedding_dim,
                router_hidden_dim=router_hidden_dim,
            )
        for layer_idx in self.decoder_moe_layers:
            self._install_moe_layer(
                block=self.base_model.decoder.block[layer_idx],
                layer_name=f"decoder.{layer_idx}",
                top_k=top_k,
                task_embedding_dim=task_embedding_dim,
                router_hidden_dim=router_hidden_dim,
            )

    def _install_moe_layer(self, block, layer_name, top_k, task_embedding_dim, router_hidden_dim):
        original_ffn = block.layer[-1]
        moe_ffn = RouterMoEFFN(
            original_ffn=original_ffn,
            num_experts=self.num_experts,
            top_k=top_k,
            layer_name=layer_name,
        )
        block.layer[-1] = moe_ffn
        self._moe_layers.append(moe_ffn)
        self.task_gates.append(nn.Sequential(
            nn.LayerNorm(int(task_embedding_dim)),
            nn.Linear(int(task_embedding_dim), int(router_hidden_dim)),
            nn.Tanh(),
            nn.Linear(int(router_hidden_dim), self.num_experts),
        ))

    def _set_routing_context(self, task_ids):
        task_emb = self.task_embedding(task_ids)
        gate_probs_list = []
        sparse_gates = []
        for gate, moe_layer in zip(self.task_gates, self._moe_layers, strict=True):
            logits = gate(task_emb)
            probs_fp32 = F.softmax(logits.float(), dim=-1)
            gate_probs_list.append(probs_fp32)
            sparse_gates.append(moe_layer.compute_sparse_gate(probs_fp32)[2])

        expert_rows = self._build_expert_rows(sparse_gates)
        for moe_layer, sparse_gate, layer_rows in zip(
            self._moe_layers, sparse_gates, expert_rows, strict=True
        ):
            moe_layer.set_routing_context(sparse_gate, layer_rows)
        return gate_probs_list

    def _build_expert_rows(self, sparse_gates):
        selected = (torch.stack(sparse_gates) > 0).cpu()
        rows, sizes = [], []
        for layer_selected in selected:
            for expert_idx in range(self.num_experts):
                expert_rows = torch.nonzero(layer_selected[:, expert_idx], as_tuple=False).squeeze(-1)
                rows.append(expert_rows)
                sizes.append(expert_rows.numel())
        chunks = torch.cat(rows).to(sparse_gates[0].device).split(sizes)
        return [
            [c if c.numel() > 0 else None
             for c in chunks[i * self.num_experts:(i + 1) * self.num_experts]]
            for i in range(len(sparse_gates))
        ]

    def _compute_task_separation_loss(self, gate_probs_per_layer):
        m = self.cosmax
        all_task_ids = torch.arange(
            self.num_tasks,
            device=gate_probs_per_layer[0].device,
            dtype=torch.long,
        )
        active_task_embeddings = self.task_embedding(all_task_ids)
        hinge_loss_layers = []
        for gate in self.task_gates:
            active_gate_probs = F.softmax(
                gate(active_task_embeddings).float(),
                dim=-1,
            )
            normalized_probs = F.normalize(active_gate_probs, p=2, dim=-1)
            sim = normalized_probs @ normalized_probs.transpose(0, 1)
            off_diag = ~torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
            pair_cos = sim.masked_select(off_diag)
            hinge_loss_layers.append(F.relu(pair_cos - m).mean())

        return torch.stack(hinge_loss_layers).mean()

    @staticmethod
    def _strip_dataset_columns(kwargs):
        for key in EXTRA_COLUMNS:
            kwargs.pop(key, None)

    def forward(self, input_ids, attention_mask, labels, task_id, **kwargs):
        self._strip_dataset_columns(kwargs)
        kwargs.pop("num_items_in_batch", None)

        gate_probs_list = self._set_routing_context(task_id)
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )
        self._last_task_separation_loss = self._compute_task_separation_loss(
            gate_probs_list
        )
        return outputs

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, task_id, **kwargs):
        self._strip_dataset_columns(kwargs)

        num_beams = kwargs.get("num_beams") or self.generation_config.num_beams or 1
        if self._has_decoder_moe and num_beams > 1:
            raise ValueError(
                "Decoder MoE layers are incompatible with beam search "
                f"(num_beams={num_beams}). Use greedy / sampling decoding "
                "or disable --decoder_moe_layers."
            )

        self._set_routing_context(task_id)
        return self.base_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
