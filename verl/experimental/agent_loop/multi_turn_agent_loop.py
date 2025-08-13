import asyncio
import json
import logging
import os
import re
import functools
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.utils.dataset.vision_utils import process_image
from verl.utils.model import compute_position_id_with_mask

import verl.utils.torch_functional as verl_F

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


SYSTEM_PROMPT = """You are a professional assistant skilled in understanding temporal videos and estimating task progress.
You will be given a previous chain of thought (CoT) that summarizes the key steps already completed and the remaining unfinished steps, along with incremental egocentric video frames.
Your job is to understand the steps that have already been completed, update the chain of thought and estimate the current task progress based on the newly observed video frames. Use the following output format:
<think>
Updated chain of thought based on previous CoT and current observations, revising both the completed steps and the unfinished steps.
</think>
<answer>
Task completion progress, an integer between 0 and 100.
</answer>

History CoT: {history_cot}
Images: 
"""


@register("multiturn_agent")
class MultiTurnAgentLoop(AgentLoopBase):
    """Naive agent loop that only do multi-turn chat completion."""
    @classmethod
    def init_class(cls, config, processor, **kwargs):
        if cls._class_initialized:
            return
        cls._class_initialized = True
        print("Performing class-level MUltiTurnAgentLoop initialization")

        cls.processor = processor
        cls.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        cls.response_length = config.actor_rollout_ref.rollout.response_length


    @rollout_trace_op
    async def run(self, messages: list[dict[str, Any]], extra_info: dict[str, Any], sampling_params: dict[str, Any]) -> AgentLoopOutput:
        self.tokenizer = self.processor.tokenizer

        metrics = {}
        request_id = uuid4().hex

        multistep_images = extra_info['multistep_images']
        num_turns = len(multistep_images) // 3
        assert num_turns * 3 == len(multistep_images), f"Number of images({len(multistep_images)}) must be a multiple of 3 for multi-turn({num_turns}) processing."
        multiturn_output = []

        history_cot = "This is the initial step, no history available."
        for idx in range(num_turns):
            current_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": SYSTEM_PROMPT.format(history_cot=history_cot)},
                        {"type": "image", "image": multistep_images[idx * 3 + 0]["image"]},
                        {"type": "image", "image": multistep_images[idx * 3 + 1]["image"]},
                        {"type": "image", "image": multistep_images[idx * 3 + 2]["image"]},
                        {"type": "text", "text": "\nQuestion: " + messages[0]["content"] + "\nOutput: "},
                    ]
                },
            ]

            def get_row_dict(current_messages, multistep_images, idx, extra_info):
                row_dict = {}

                raw_prompt = self.processor.apply_chat_template(current_messages, add_generation_prompt=True, tokenize=False)
                multi_modal_data = {}
                images = [process_image(image) for image in multistep_images[idx * 3 + 0 : idx * 3 + 3]]
                multi_modal_data["image"] = images

                model_inputs = self.processor(text=[raw_prompt], images=images, videos=None, return_tensors="pt")
                input_ids = model_inputs.pop("input_ids")
                attention_mask = model_inputs.pop("attention_mask")

                if "second_per_grid_ts" in model_inputs:
                    model_inputs.pop("second_per_grid_ts")

                row_dict["multi_modal_data"] = multi_modal_data  # this
                row_dict["multi_modal_inputs"] = dict(model_inputs)
                row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

                prompt_ids = input_ids[0].tolist()
                row_dict["prompt_ids"] = prompt_ids

                input_ids, attention_mask = verl_F.postprocess_data(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=self.prompt_length,
                    pad_token_id=self.tokenizer.pad_token_id,
                    left_pad=True,
                    truncation='error',
                )

                if self.processor is not None and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__:
                    from verl.models.transformers.qwen2_vl import get_rope_index

                    position_ids = [
                        get_rope_index(
                            self.processor,
                            input_ids=input_ids[0],
                            image_grid_thw=model_inputs.get("image_grid_thw"),
                            video_grid_thw=model_inputs.get("video_grid_thw"),
                            second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                            attention_mask=attention_mask[0],
                        )
                    ]  # (1, 3, seq_len)

                else:
                    position_ids = compute_position_id_with_mask(attention_mask)

                row_dict["input_ids"] = input_ids[0]
                row_dict["attention_mask"] = attention_mask[0]
                row_dict["position_ids"] = position_ids[0]

                raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
                row_dict["raw_prompt_ids"] = raw_prompt_ids

                row_dict["raw_prompt"] = current_messages
                row_dict["item_id"] = extra_info['item_id']
                row_dict["step_id"] = idx
                row_dict["bin"] = extra_info['bins'][idx]
                row_dict["progress"] = extra_info['progresses'][idx]
                row_dict["reward_model"] = {"ground_truth": f'{row_dict["progress"]},{row_dict["bin"]}'}

                return row_dict
            
            row_dict = await self.loop.run_in_executor(
                None,
                functools.partial(get_row_dict, current_messages, multistep_images, idx, extra_info)
            )
            prompt = {"prompt_token_ids": row_dict["raw_prompt_ids"], "multi_modal_data": row_dict["multi_modal_data"]}

            with simple_timer("generate_sequences", metrics):
                response_ids = await self.server_manager.generate(  # generate response  TODO: Need multimodal input
                    request_id=request_id, prompt=prompt, sampling_params=sampling_params
                )
                response_mask = [1] * len(response_ids)  # No tool response

                multiturn_output.append(AgentLoopOutput(
                    prompt_ids=row_dict.pop("prompt_ids"),
                    data_info=row_dict,
                    response_ids=response_ids[: self.response_length],
                    response_mask=response_mask[: self.response_length],
                    num_turns=2 * num_turns + 1,
                    metrics=metrics,
                ))
            
            history_cot = self.processor.decode(response_ids[: self.response_length], skip_special_tokens=True)
            match = re.search(r"<think>(.*?)</think>", history_cot, re.DOTALL)
            if match:
                history_cot = match.group(1).strip()
            else:
                history_cot = history_cot
            
        return multiturn_output