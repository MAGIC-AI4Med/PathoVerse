"""PathoVerse model."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AddedToken, AutoModelForImageTextToText, AutoTokenizer

from .data import WSI_DIMS
from .heads import RegressionHead, SurvivalHead, WSIProjector, logistic_hazard_loss
from .inputs import IGNORE, compose, pad_embeddings
from .questions import choices
from .resampler import PromptConditionedPatchResampler
from .routed_lora import (
    ROUTE_FAMILIES,
    RoutedLoRALinear,
    _RoutedLoRARouteCache,
    replace_linear_with_routed_lora,
    zero_grad_anchor,
)


class PathoVerse(nn.Module):
    def __init__(
        self, config, *, device=None, backbone=None, tokenizer=None, backbone_dtype=None
    ):
        super().__init__()
        self.config = dict(config)
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(config["backbone"])
        self.llm = backbone or AutoModelForImageTextToText.from_pretrained(
            config["backbone"],
            device_map={"": device} if device is not None else None,
            # FP32 master parameters preserve small optimizer updates.
            dtype=backbone_dtype
            or (torch.float32 if config.get("trainable") == "full" else torch.bfloat16),
            attn_implementation=config.get("attention_backend", "sdpa"),
        )
        self.tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    AddedToken(t, normalized=False, special=True)
                    for t in ("<REG>", "<SRV>")
                ]
            }
        )
        if len(self.tokenizer) != self.llm.get_input_embeddings().num_embeddings:
            self.llm.resize_token_embeddings(len(self.tokenizer))
        self.task_ids = [
            self.tokenizer.convert_tokens_to_ids(t) for t in ("<REG>", "<SRV>")
        ]
        self.vision_ids = [
            self.tokenizer.convert_tokens_to_ids(t)
            for t in ("<|vision_start|>", "<|vision_end|>")
        ]
        self.llm.config.pad_token_id = (
            self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        )
        self.llm.config.use_cache = False
        self.llm.config.text_config.use_cache = False
        self.llm.requires_grad_(False)
        hidden = self.llm.config.text_config.hidden_size
        self._initialize_task_rows()
        with torch.device(self.llm.get_input_embeddings().weight.device):
            self.special_lm_head = nn.Linear(hidden, 2)
            with torch.no_grad():
                self.special_lm_head.weight.copy_(
                    self.llm.get_output_embeddings().weight[self.task_ids].float()
                )
                self.special_lm_head.bias.zero_()
            resampler = dict(config["resampler"])
            self.patch_resampler = PromptConditionedPatchResampler(
                llm_hidden_size=hidden, **resampler
            )
            with torch.no_grad():
                # Chunk the vocabulary to avoid a multi-GB temporary FP32 tensor.
                weight = self.llm.get_input_embeddings().weight
                rms_sum = sum(
                    x.float().square().mean(-1).sqrt().sum() for x in weight.split(4096)
                )
                self.patch_resampler.set_output_rms(float(rms_sum / len(weight)))
            scaling = config.get("head_scaling", [0, 0, 0])
            self.wsi_projector = (
                WSIProjector(
                    [WSI_DIMS[s] for s in config["wsi_sources"]],
                    hidden,
                    scaling[2],
                    config.get("wsi_dropout", 0.3),
                )
                if config["wsi_sources"]
                else None
            )
            self.regression_head = RegressionHead(hidden, scaling[0])
            self.survival_head = SurvivalHead(
                hidden,
                config.get("survival_intervals", 6),
                config.get("survival_dropout", 0.6),
                scaling[1],
            )
        lora = config.get("lora")
        if lora:
            targets = lora.get("targets") or sorted(
                {
                    n.rsplit(".", 1)[-1]
                    for n, m in self.language_model.named_modules()
                    if isinstance(m, nn.Linear)
                }
            )
            count = replace_linear_with_routed_lora(
                self.language_model,
                targets,
                lora["rank"],
                lora["alpha"],
                lora.get("dropout", 0.1),
                ROUTE_FAMILIES,
                lora.get("family_rank"),
                lora.get("family_alpha"),
            )
            if not count:
                raise ValueError("No language-model linear layers matched LoRA targets")
        self.set_trainable(config.get("trainable", "all"))
        if config.get("gradient_checkpointing", True):
            # Non-reentrant checkpointing supports routed unused parameters in DDP.
            self.llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    @property
    def language_model(self):
        return self.llm.model.language_model

    @torch.no_grad()
    def _initialize_task_rows(self):
        for token, words in zip(
            self.task_ids,
            [("value", "number", "score"), ("survival", "risk", "hazard")],
        ):
            ids = [self.tokenizer.convert_tokens_to_ids(w) for w in words]
            ids = [i for i in ids if i is not None and i >= 0]
            emb, head = (
                self.llm.get_input_embeddings().weight,
                self.llm.get_output_embeddings().weight,
            )
            base = emb[ids].mean(0) if ids else emb.mean(0)
            emb[token] = base + 1e-3 * torch.randn_like(base)
            head[token] = head[ids].mean(0) if ids else head.mean(0)

    def set_trainable(self, mode):
        if mode not in ("full", "all", "alignment", "family_only", "shared_only"):
            raise ValueError(f"Unknown trainable mode: {mode}")
        if mode in ("family_only", "shared_only") and not self.config.get("lora"):
            raise ValueError(f"{mode} requires routed LoRA")
        for name, param in self.named_parameters():
            if mode in ("family_only", "shared_only"):
                param.requires_grad_(
                    (".family_lora." if mode == "family_only" else ".shared_lora.")
                    in name
                )
            else:
                param.requires_grad_(
                    not name.startswith("llm.") or (mode == "all" and "_lora." in name)
                )

        if mode == "full":
            for module in (
                self.language_model,
                self.llm.get_input_embeddings(),
                self.llm.get_output_embeddings(),
            ):
                module.float().requires_grad_(True)
            self._has_full_backbone = True
        self.config["trainable"] = mode

    def route(self, families):
        active = None
        if getattr(self, "_fsdp_enabled", False) and self.training:
            mask = torch.zeros(
                len(ROUTE_FAMILIES), device=families.device, dtype=torch.int32
            )
            mask.scatter_(0, families, 1)
            torch.distributed.all_reduce(mask, op=torch.distributed.ReduceOp.MAX)
            active = mask.bool().tolist()
        context = _RoutedLoRARouteCache(families, len(ROUTE_FAMILIES), active)
        for module in self.language_model.modules():
            if isinstance(module, RoutedLoRALinear):
                module.set_route_family(context)
        # Keep routing available during checkpoint recomputation.

    @contextmanager
    def attention_backend(self, name):
        configs = [self.llm.config, self.llm.config.text_config]
        old = [c._attn_implementation for c in configs]
        for c in configs:
            c._attn_implementation = name
        try:
            yield
        finally:
            for c, value in zip(configs, old):
                c._attn_implementation = value

    def prompt_context(self, batch):
        embedding = self.llm.get_input_embeddings()
        sequences = [
            embedding(ids[mask])
            for ids, mask in zip(batch["context_ids"], batch["context_mask"])
        ]
        inputs = pad_embeddings(sequences)
        was_training = self.language_model.training
        self.language_model.eval()
        try:
            with (
                torch.no_grad(),
                torch.autocast("cuda", dtype=torch.bfloat16),
                self.attention_backend("sdpa"),
            ):
                output = self.language_model(
                    **inputs, output_hidden_states=True, use_cache=False
                )
        finally:
            self.language_model.train(was_training)
        layer = self.config.get("prompt_context_layer", "auto")
        if layer == "auto":
            layer = max(1, round((len(output.hidden_states) - 1) * 2 / 3))
        context = output.hidden_states[int(layer)]
        if int(layer) in (-1, len(output.hidden_states) - 1):
            context = self.language_model.norm(context)
        rows = batch["image_batch_indices"]
        return context[rows].detach().float(), inputs["attention_mask"][rows]

    def prepare(self, batch):
        self.route(batch["route_family"])
        count = len(batch["input_ids"])
        device = batch["input_ids"].device
        projected, wsi = None, None
        patch_anchor = batch["input_ids"].new_zeros((), dtype=torch.float32)
        has_patch = batch["features"] is not None
        any_patch = has_patch
        if getattr(self, "_fsdp_enabled", False):
            presence = torch.tensor(int(has_patch), device=device)
            torch.distributed.all_reduce(presence, op=torch.distributed.ReduceOp.MAX)
            any_patch = bool(presence)
        with torch.autocast("cuda", enabled=False):
            if any_patch:
                # All FSDP ranks enter the same sequence of decoder collectives.
                context, mask = self.prompt_context(batch)
                if has_patch:
                    projected = self.patch_resampler(
                        batch["features"].float(),
                        context,
                        mask,
                        batch["feature_shapes"],
                    )
                elif self.training:
                    patch_anchor = sum(
                        (
                            zero_grad_anchor(p)
                            for p in self.patch_resampler.parameters()
                            if p.requires_grad
                        ),
                        patch_anchor,
                    )
            if self.wsi_projector is not None:
                wsi = self.wsi_projector(batch["wsi_features"])
        keep_patch = torch.ones(count, dtype=torch.bool, device=device)
        keep_wsi = torch.ones_like(keep_patch)
        if self.training:
            keep_patch = torch.rand(count, device=device) >= self.config.get(
                "patch_dropout", 0.2
            )
            keep_wsi = torch.rand(count, device=device) >= self.config.get(
                "wsi_modality_dropout", 0.2
            )
            if projected is not None and wsi is not None:
                dropped = ~keep_patch & ~keep_wsi
                restore = (torch.rand(count, device=device) < 0.5) & dropped
                keep_patch |= restore
                keep_wsi |= dropped & ~restore
        patch = projected
        inputs = compose(
            self.llm, batch, patch, wsi, keep_patch, keep_wsi, self.vision_ids
        )
        anchor = sum(
            (zero_grad_anchor(x) for x in (patch, wsi) if x is not None),
            inputs["inputs_embeds"].new_zeros(()),
        )
        return inputs, anchor + patch_anchor

    def forward(self, batch):
        inputs, anchor = self.prepare(batch)
        labels = inputs.pop("labels")
        if self.training and self.config.get("gradient_checkpointing", True):
            inputs["inputs_embeds"].requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.language_model(**inputs, use_cache=False).last_hidden_state
            active = labels[:, 1:] != IGNORE
            selected = hidden[:, :-1][active]
            logits = self.llm.get_output_embeddings()(selected)
        with torch.autocast("cuda", enabled=False):
            logits = logits.float()
            special = self.special_lm_head(selected.float())
            logits = logits.index_copy(
                1, torch.tensor(self.task_ids, device=logits.device), special
            )
            lm_loss = (
                F.cross_entropy(logits, labels[:, 1:][active])
                if active.any()
                else zero_grad_anchor(hidden)
            )
            losses = []
            for task, token, head in zip(
                ("regression", "survival"),
                self.task_ids,
                (self.regression_head, self.survival_head),
            ):
                positions = (
                    torch.where(
                        labels == token,
                        torch.arange(labels.shape[1], device=labels.device),
                        -1,
                    )
                    .max(1)
                    .values
                )
                valid = positions >= 0
                if task == "regression":
                    valid &= torch.isfinite(batch["regression_targets"])
                else:
                    valid &= torch.tensor(
                        [x is not None for x in batch["survival_targets"]],
                        device=valid.device,
                    )
                rows = valid.nonzero().flatten()
                if len(rows):
                    prediction = head(hidden[rows, positions[rows]].float())
                    if task == "regression":
                        loss = F.smooth_l1_loss(
                            prediction.squeeze(-1),
                            batch["regression_targets"][rows].float(),
                        )
                    else:
                        bins = [
                            batch["survival_targets"][i]["bins"] for i in rows.tolist()
                        ]
                        y = torch.tensor(
                            [b["target_y"] for b in bins], device=prediction.device
                        )
                        mask = torch.tensor(
                            [b["at_risk_mask"] for b in bins], device=prediction.device
                        )
                        loss = logistic_hazard_loss(prediction, y.float(), mask.float())
                else:
                    loss = sum(
                        (
                            p.float().square().mean() * 1e-6
                            for p in head.parameters()
                            if p.requires_grad
                        ),
                        zero_grad_anchor(hidden),
                    )
                losses.append(loss)
            components = [lm_loss, *losses]
            loss = (
                sum(
                    w * v
                    for w, v in zip(
                        self.config.get("loss_weights", [8, 0.5, 0.03]), components
                    )
                )
                + anchor
            )
        return {
            "loss": loss,
            "lm_loss": lm_loss.detach(),
            "reg_loss": losses[0].detach(),
            "srv_loss": losses[1].detach(),
        }

    @torch.no_grad()
    def predict(self, batch, max_new_tokens=32):
        if self.training:
            raise RuntimeError("Call model.eval() before predict()")
        inputs, _ = self.prepare(batch)
        inputs.pop("labels")
        with (
            torch.autocast("cuda", dtype=torch.bfloat16),
            self.attention_backend("sdpa"),
        ):
            generated = self.llm.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=True,
                synced_gpus=getattr(self, "_fsdp_enabled", False),
                eos_token_id=[
                    self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                    self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
                ],
                pad_token_id=self.llm.config.pad_token_id,
            )
        predictions = [{} for _ in batch["metadata"]]
        for i, row in enumerate(batch["metadata"]):
            if not row["category"].startswith("mcqa::"):
                continue
            result = predictions[i]
            result["prediction_text"] = self.tokenizer.decode(
                generated.sequences[i], skip_special_tokens=True
            ).strip()
            result["mcqa_choice_logits"] = {}
            for letter in choices(row):
                ids = self.tokenizer.encode(letter, add_special_tokens=False)
                if len(ids) == 1 and generated.scores:
                    result["mcqa_choice_logits"][letter] = float(
                        generated.scores[0][i, ids[0]]
                    )
        # Predict from task-token states without reference targets.
        sequences, tasks = [], []
        for i, row in enumerate(batch["metadata"]):
            task = row["category"].split("::")[0]
            sequence = inputs["inputs_embeds"][i][inputs["attention_mask"][i]]
            if task in ("regression", "survival"):
                token = self.task_ids[0 if task == "regression" else 1]
                sequence = torch.cat(
                    (
                        sequence,
                        self.llm.get_input_embeddings()(
                            torch.tensor([token], device=sequence.device)
                        ),
                    )
                )
            sequences.append(sequence)
            tasks.append(task)
        decision_inputs = pad_embeddings(sequences)
        with (
            torch.autocast("cuda", dtype=torch.bfloat16),
            self.attention_backend("sdpa"),
        ):
            hidden = (
                self.language_model(**decision_inputs, use_cache=False)
                .last_hidden_state[:, -1]
                .float()
            )
        with torch.autocast("cuda", enabled=False):
            for i, task in enumerate(tasks):
                if task == "regression":
                    predictions[i]["regression_prediction"] = float(
                        self.regression_head(hidden[i : i + 1]).squeeze()
                    )
                elif task == "survival":
                    hazards = self.survival_head(hidden[i : i + 1]).sigmoid()[0]
                    predictions[i]["survival_prediction"] = {
                        "method": "discrete",
                        "risk_score": float(hazards.sum()),
                        "survival_probs": (1 - hazards).cumprod(0).tolist(),
                        "hazards": hazards.tolist(),
                    }
        return predictions
