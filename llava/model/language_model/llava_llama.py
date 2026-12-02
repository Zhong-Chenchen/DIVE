#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
import logging
import math
import warnings



from transformers import AutoConfig, AutoModelForCausalLM
from .configuration_llama import LlamaConfig

from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput


from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
from .modeling_llama_self import LlamaForCausalLM as DiveLlamaForCausalLM
from .dive import DIVE


# --------------------LLaVA------------------------------
class LlavaConfig(LlamaConfig):
    model_type = "llava_llama"


class LlavaLlamaModel(LlavaMetaModel, DIVE):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaLlamaModel, self).__init__(config)


class LlavaLlamaForCausalLM(DiveLlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config):
        super(DiveLlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                image_sizes
            )

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                image_sizes=image_sizes
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        attention_mask = kwargs.get("attention_mask", None)
        position_ids = kwargs.get("position_ids", None)
        fast_cached_no_mask = (
            past_key_values is not None
            and attention_mask is not None
            and position_ids is None
            and bool(getattr(self.model, "_DROP_GENERATION_ATTENTION_MASK", False))
        )
        if fast_cached_no_mask:
            # NOTE: this path assumes the cached length is the number of processed
            # tokens. That holds for the mixed cache (uniform_kv_cache=False) but
            # not for a pruned uniform cache; keep _DROP_GENERATION_ATTENTION_MASK
            # off when uniform_kv_cache is enabled (the default path below handles
            # the pruned cache via the model's position hand-off).
            if hasattr(past_key_values, "seen_tokens"):
                past_length = past_key_values.seen_tokens
            else:
                past_length = past_key_values[0][0].shape[2]
            if attention_mask.shape[1] > input_ids.shape[1]:
                unprocessed = attention_mask.shape[1] - past_length
                input_ids = input_ids[:, -unprocessed:]
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            position_ids = torch.arange(
                past_length,
                past_length + input_ids.shape[1],
                dtype=torch.long,
                device=input_ids.device,
            ).unsqueeze(0)
            if input_ids.shape[0] != 1:
                position_ids = position_ids.expand(input_ids.shape[0], -1)
            inputs = {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": None,
            }
        else:
            # DIVE's uniform KV cache stores fewer keys than the tokens that were
            # processed (pruning drops the visual span), while `generate` still
            # carries the full original token history in `input_ids` and
            # `attention_mask`. The cached length therefore under-counts the
            # processed tokens, and the slicing above (in the parent) would keep
            # already-processed ids (a 2-token "decode" that re-enters the
            # selector). The original-position hand-off is the processed-token
            # count, so use it to drop those ids; the parent then re-slices with
            # the cached length, which is harmless once only the unprocessed
            # tail is left.
            dive_past_length = getattr(self.model, "_dive_next_position_id", None)
            if (
                past_key_values is not None
                and attention_mask is not None
                and dive_past_length is not None
            ):
                if isinstance(past_key_values, Cache):
                    cache_length = past_key_values.get_seq_length()
                else:
                    cache_length = past_key_values[0][0].shape[2]
                if int(dive_past_length) > int(cache_length):
                    unprocessed = attention_mask.shape[1] - int(dive_past_length)
                    if 0 < unprocessed < input_ids.shape[1]:
                        input_ids = input_ids[:, -unprocessed:]
            inputs = super().prepare_inputs_for_generation(
                input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
            )
        if images is not None:
            inputs['images'] = images
        if image_sizes is not None:
            inputs['image_sizes'] = image_sizes
        return inputs

AutoConfig.register("llava_llama", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaForCausalLM)
