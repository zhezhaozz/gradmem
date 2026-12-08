"""Full-context LoRA and separate WRITE/READ operations for the PubMedQA pilot."""

from dataclasses import dataclass

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from grad_memgpt import GradMemGPT, get_backbone
from pubmedqa_pilot.data import LABELS

PROMPT_VERSION = "pubmedqa-evidence-v1"
CHAT_TEMPLATE_DATE = "01 Jan 2025"  # Freeze templates that otherwise insert today's date.
MARKER = "<<<PUBMEDQA_EVIDENCE_PLACEHOLDER>>>"
INSTRUCTION = ("Answer the research question using the supplied biomedical evidence. "
               "Respond with exactly yes, no, or maybe.")


def full_context_lora_config():
    """Match the pilot writer's LoRA capacity and targets, applied at READ."""
    return {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "bias": "none",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


@dataclass
class EncodedExample:
    pmid: str
    context: list
    prefix: list
    suffix: list
    label: str


class PromptEncoder:
    """Replace exactly the evidence region of the same chat prompt with memory.

    Both arms use segmented tokenization: prefix + evidence/memory + suffix +
    candidate. Candidates are appended as complete token sequences, without EOS.
    """
    def __init__(self, tokenizer, max_context_tokens=None):
        if not tokenizer.chat_template:
            raise ValueError("The pilot requires an instruction model with a chat template")
        self.tokenizer = tokenizer
        self.max_context_tokens = max_context_tokens
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id
        if self.pad_id is None:
            raise ValueError("Tokenizer needs a pad or EOS token")
        self.candidates = {label: self.ids(label) for label in LABELS}
        if any(not value for value in self.candidates.values()):
            raise ValueError("Empty candidate token sequence")

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode(self, row):
        if MARKER in row["question"]:
            raise ValueError("Question contains reserved evidence marker")
        messages = [{"role": "system", "content": INSTRUCTION},
                    {"role": "user", "content": f"Evidence:\n{MARKER}\n\nQuestion: {row['question']}"}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      date_string=CHAT_TEMPLATE_DATE)
        if rendered.count(MARKER) != 1:
            raise ValueError("Chat template did not preserve the evidence marker exactly once")
        prefix, suffix = rendered.split(MARKER)
        context = self.ids(row["context"])
        if not context:
            raise ValueError(f"{row['pmid']}: empty context")
        if self.max_context_tokens is not None and len(context) > self.max_context_tokens:
            raise ValueError(f"{row['pmid']}: {len(context)} evidence tokens exceed limit "
                             f"{self.max_context_tokens}; no truncation performed")
        return EncodedExample(row["pmid"], context, self.ids(prefix), self.ids(suffix), row["label"])

    def contexts(self, examples, device):
        ids = [torch.tensor(e.context, dtype=torch.long, device=device) for e in examples]
        padded = pad_sequence(ids, batch_first=True, padding_value=self.pad_id)
        lengths = torch.tensor([len(e.context) for e in examples], device=device)
        mask = torch.arange(padded.size(1), device=device)[None, :] < lengths[:, None]
        return padded, mask


def position_ids(mask):
    return (mask.long().cumsum(-1) - 1).clamp_min(0)


def answer_log_probs(logits, targets):
    """Sum full candidate log probabilities; targets mask every non-answer token."""
    shift_targets = targets[:, 1:]
    mask = shift_targets.ne(-100)
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                             shift_targets.reshape(-1), ignore_index=-100, reduction="none")
    losses = losses.view_as(shift_targets)
    counts = mask.sum(1)
    if (counts == 0).any():
        raise ValueError("Every READ sequence must contain an answer target")
    return -losses.sum(1), counts


def build_read_batch(base_model, examples, candidate_ids, memories=None):
    """Only examples' prefix/suffix and memory are read in the memory condition."""
    embed = base_model.get_input_embeddings()
    device = embed.weight.device
    sequences, targets = [], []
    for i, (example, answer) in enumerate(zip(examples, candidate_ids)):
        def embeddings(ids):
            return embed(torch.tensor(ids, dtype=torch.long, device=device))
        # Match the reader's embedding dtype without detaching the memory graph.
        evidence = embeddings(example.context) if memories is None else memories[i].to(embed.weight.dtype)
        sequence = torch.cat([embeddings(example.prefix), evidence,
                              embeddings(example.suffix), embeddings(answer)], dim=0)
        target = torch.full((sequence.size(0),), -100, dtype=torch.long, device=device)
        target[-len(answer):] = torch.tensor(answer, device=device)
        sequences.append(sequence)
        targets.append(target)
    padded = pad_sequence(sequences, batch_first=True)
    target_batch = pad_sequence(targets, batch_first=True, padding_value=-100)
    lengths = torch.tensor([s.size(0) for s in sequences], device=device)
    mask = torch.arange(padded.size(1), device=device)[None, :] < lengths[:, None]
    return padded, mask, target_batch


def read_answers(base_model, examples, candidate_ids, memories=None):
    inputs, mask, targets = build_read_batch(base_model, examples, candidate_ids, memories)
    hidden = get_backbone(base_model)(inputs_embeds=inputs, attention_mask=mask,
                                      position_ids=position_ids(mask), use_cache=False,
                                      return_dict=True).last_hidden_state
    # Llama's unchanged READ head is needed only at answer-predicting positions.
    # Avoid allocating [batch, full_context_length, vocabulary] baseline logits.
    batch_idx, time_idx = targets[:, 1:].ne(-100).nonzero(as_tuple=True)
    if batch_idx.numel() == 0:
        raise ValueError("No answer targets")
    logits = base_model.get_output_embeddings()(hidden[batch_idx, time_idx])
    token_logp = -F.cross_entropy(logits.float(), targets[batch_idx, time_idx + 1], reduction="none")
    scores = torch.zeros(inputs.size(0), device=inputs.device, dtype=token_logp.dtype)
    scores = scores.scatter_add(0, batch_idx, token_logp)
    counts = torch.bincount(batch_idx, minlength=inputs.size(0))
    if (counts == 0).any():
        raise ValueError("Every READ sequence must contain answer targets")
    return scores, counts


class PubMedQAFullContextLoRA(torch.nn.Module):
    """Answer-only SFT with full evidence; adapters stay active during evaluation."""

    n_mem_tokens = 0

    def __init__(self, backbone, lora_config=None):
        super().__init__()
        self.lora_config = full_context_lora_config() if lora_config is None else lora_config
        if self.lora_config != full_context_lora_config():
            raise ValueError("Full-context baseline requires the fixed rank-8 pilot LoRA configuration")
        dtype = backbone.get_input_embeddings().weight.dtype
        backbone.config.use_cache = False
        for param in backbone.parameters():
            param.requires_grad_(False)
        self.model = get_peft_model(backbone, LoraConfig(task_type=TaskType.CAUSAL_LM, **self.lora_config))
        # PEFT may promote adapters to FP32; use the same uniform policy as GradMem.
        self.to(dtype=dtype)

    def answer_loss(self, examples, encoder):
        logp, counts = read_answers(self.model, examples, [encoder.candidates[e.label] for e in examples])
        return (-logp / counts).mean(), {}

    def adapter_state(self):
        return trainable_state(self)

    def load_adapter_state(self, state):
        load_trainable_state(self, state, "Adapter")


def trainable_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model, state, component):
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError(f"{component} checkpoint mismatch: missing={expected - set(state)}, extra={set(state) - expected}")
    parameters = dict(model.named_parameters())
    # Validate every tensor before modifying any parameter.
    for name, value in state.items():
        if value.shape != parameters[name].shape:
            raise ValueError(f"{component} shape mismatch: {name}")
        if value.dtype != parameters[name].dtype:
            raise ValueError(f"{component} dtype mismatch: {name}: {value.dtype} != {parameters[name].dtype}")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)


class PubMedQAGradMem(GradMemGPT):
    """Reuse upstream memory/LoRA/head initialization with a masked pilot interface.

    The restricted configuration deliberately keeps the reviewed experiment fixed.
    The upstream forward() and other dataset runners retain their original behavior.
    """
    def __init__(self, config, backbone=None):
        if (config.grad_mode != "second" or config.last_K_second_order != config.K
                or config.K < 1 or config.use_adam or config.n_mem_tokens < 1
                or config.mem_proj_mode != "proj" or not config.use_write_head
                or not config.use_write_lora or not config.freeze_backbone
                or config.n_ctrl_tokens != 0 or config.add_inner_loss_to_outer
                or config.use_gradient_checkpointing or config.attn_implementation != "eager"):
            raise ValueError("PubMedQA pilot requires frozen backbone, WRITE LoRA/head, shared projection, "
                             "SGD, full second-order updates and eager attention without checkpointing")
        super().__init__(config, backbone=backbone)
        # Match upstream BF16 runs: cast the complete wrapper after creating the
        # memory/head/projection and PEFT adapters, which can initialize in FP32.
        self.to(dtype=self.model.get_input_embeddings().weight.dtype)

    def write_context(self, context_ids, context_mask, meta_train=False):
        """WRITE has no query or target argument. Test-time graphs are discarded each step."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError("WRITE needs autograd; use no_grad, not inference_mode, around evaluation")
        if context_ids.shape != context_mask.shape or not context_mask.any(1).all():
            raise ValueError("Context mask must match input and contain evidence in every row")
        with torch.enable_grad():
            memory = self.mem.unsqueeze(0).expand(context_ids.size(0), -1, -1).clone()
            if not meta_train:
                memory = memory.detach().requires_grad_(True)
            context = self.model.get_input_embeddings()(context_ids)
            mask = torch.cat([torch.ones(memory.shape[:2], dtype=torch.bool, device=memory.device),
                              context_mask.bool()], dim=1)
            labels = context_ids.masked_fill(~context_mask.bool(), -100)
            losses = []
            for _ in range(self.K):
                projected = self.mem_proj(memory).to(context.dtype)
                inputs = torch.cat([projected, context], dim=1)
                hidden = get_backbone(self.model)(inputs_embeds=inputs, attention_mask=mask,
                                                  position_ids=position_ids(mask), use_cache=False,
                                                  return_dict=True).last_hidden_state
                # Last memory token predicts the first evidence token.
                logits = self.write_head(hidden[:, self.n_mem_tokens - 1:-1].to(self.write_head.weight.dtype))
                token_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                             labels.reshape(-1), ignore_index=-100, reduction="none")
                per_sample = token_loss.view_as(labels).sum(1) / context_mask.sum(1)
                gradient, = torch.autograd.grad(per_sample.sum(), memory, create_graph=meta_train)
                if not torch.isfinite(gradient).all() or not torch.isfinite(per_sample).all():
                    raise FloatingPointError("Non-finite WRITE loss/gradient")
                losses.append(per_sample.detach())
                memory = memory - self.lr * gradient  # Keep the model dtype and the training graph.
                if not meta_train:
                    memory = memory.detach().requires_grad_(True)
            projected = self.mem_proj(memory)
            if not meta_train:
                projected = projected.detach()
        return projected, {"write_losses": torch.stack(losses, dim=1).cpu().tolist()}

    def read_answers(self, memories, examples, candidate_ids):
        with self._disable_write_lora():
            return read_answers(self.model, examples, candidate_ids, memories)

    def answer_loss(self, examples, encoder):
        device = self.mem.device
        ids, mask = encoder.contexts(examples, device)
        memory, stats = self.write_context(ids, mask, meta_train=True)
        logp, counts = self.read_answers(memory, examples,
                                        [encoder.candidates[e.label] for e in examples])
        return (-logp / counts).mean(), stats

    def writer_state(self):
        """Save trainable writer tensors only; the frozen backbone is reproducibly reloaded."""
        return trainable_state(self)

    def load_writer_state(self, state):
        load_trainable_state(self, state, "Writer")
