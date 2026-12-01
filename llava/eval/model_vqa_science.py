import argparse
import numpy as np
import random
import torch
import os
import json
from tqdm import tqdm
import shortuuid

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path

from PIL import Image
import math

def configure_DIVE(model, args):

    if args.sparse:
        DIVE_config = {
            "K": args.pruned_layer,
            "image_token_start_index": args.image_token_start_index, 
            "image_token_length": args.image_token_length,
            "max_num_trunction": args.max_num_trunction,
            "reduction_ratio": args.reduction_ratio,
            "retain_token_num_for_llava_next": args.retain_token_num_for_llava_next,
            "pivot_image_token": args.pivot_image_token,
            "pivot_text_token": args.pivot_text_token,
        }
        model.config.DIVE_config = DIVE_config
        if hasattr(model, "get_model"):
            model.get_model().config.DIVE_config = DIVE_config

    else:
        model.config.DIVE_config = None
        if hasattr(model, "get_model"):
            model.get_model().config.DIVE_config = None


def set_seed(seed):
    """Seed python/numpy/torch so that a re-run of the same command matches."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_list(lst, n):
    """Split a list into n (roughly) equal-sized chunks"""
    chunk_size = math.ceil(len(lst) / n)  # integer division
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def eval_model(args):
    # Reproducibility: seed before anything else touches RNG state.
    set_seed(args.seed)

    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name, attn_implementation=args.attn_implementation)

    configure_DIVE(model, args)

    with open(os.path.expanduser(args.question_file), "r", encoding="utf-8") as f:
        questions = json.load(f)
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    answer_dir = os.path.dirname(answers_file)
    if answer_dir:
        os.makedirs(answer_dir, exist_ok=True)

    gen_kwargs = {
        "do_sample": True if args.temperature > 0 else False,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens,
        "use_cache": True,
    }
    print(f"[generation] {gen_kwargs} seed={args.seed}")
    if args.temperature > 0 and args.top_p >= 1.0:
        print("WARNING: temperature > 0 with top_p >= 1.0 samples from the full "
              "distribution; results are seed-dependent and not comparable to "
              "greedy runs. Pass --top_p 0.9 (etc.) or --temperature 0.")

    ans_file = open(answers_file, "w", encoding="utf-8")
    for i, line in enumerate(tqdm(questions)):
        idx = line["id"]
        question = line['conversations'][0]
        qs = question['value'].replace('<image>', '').strip()
        cur_prompt = qs

        if 'image' in line:
            image_file = line["image"]
            image_path = os.path.join(args.image_folder, image_file)
            if not os.path.isfile(image_path):
                raise FileNotFoundError(
                    f"Missing image for sample id={idx} (row {i}): {image_path}"
                )
            image = Image.open(image_path).convert('RGB')
            image_tensor = process_images([image], image_processor, model.config)[0]
            images = image_tensor.unsqueeze(0).half().cuda()
            image_sizes = [image.size]
            if getattr(model.config, 'mm_use_im_start_end', False):
                qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
            else:
                qs = DEFAULT_IMAGE_TOKEN + '\n' + qs
            cur_prompt = '<image>' + '\n' + cur_prompt
        else:
            images = None
            image_sizes = None
            continue # HACK: evaluation on SQA_IMG

        if args.single_pred_prompt:
            qs = qs + '\n' + "Answer with the option's letter from the given choices directly."
            cur_prompt = cur_prompt + '\n' + "Answer with the option's letter from the given choices directly."

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        if '1.6' in model_name: # TODO: eval for llava-1.6 (llava-next)
            text_length = input_ids.shape[-1] - 1    
            model.config.text_length = text_length  

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=images,
                image_sizes=image_sizes,
                **gen_kwargs,
            )

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": cur_prompt,
                                   "text": outputs,
                                   "answer_id": ans_id,
                                   "model_id": model_name,
                                   "metadata": {}}) + "\n")
        ans_file.flush()
    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.json")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v0")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0.0 (default) = greedy decoding, which is what the eval scripts and the paper use; > 0 enables sampling")
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--num_beams", type=int, default=1)
    # Two budgets exist in practice for SQA:
    #   * upstream LLaVA (haotian-liu/LLaVA) hardcodes 1024 here, and this repo
    #     matched that before the eval-script fixes;
    #   * the DART/paper path ran SQA through lmms-eval's scienceqa_img task with
    #     max_new_tokens=16.
    # The scripts pass --max_new_tokens explicitly (16 in scripts/v1_5/eval/sqa.sh,
    # overridable with MAX_NEW_TOKENS=1024) so either history is reproducible.
    parser.add_argument("--max_new_tokens", type=int, default=16,
                        help="answer budget; 16 = DART/paper (lmms-eval scienceqa_img), 1024 = upstream LLaVA hardcoded value and this repo's pre-fix behaviour")
    # Greedy decoding (temperature 0) is deterministic, but seeding keeps
    # sampling runs and any nondeterministic kernel behaviour reproducible too.
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--answer-prompter", action="store_true")
    parser.add_argument("--single-pred-prompt", action="store_true")

    parser.add_argument('--attn_implementation', type=str, default='flash_attention_2', help='attn_implementation')
    parser.add_argument('--sparse', default=False, action='store_true', help='sparse')
    parser.add_argument('--pruned_layer', default=2, type=int, help='prune_layer')
    parser.add_argument('--image_token_start_index', type=int, default=35, help='image_token_start_index')
    parser.add_argument('--image_token_length', type=int, default=576, help='image_token_length')
    parser.add_argument('--max_num_trunction', type=int, default=128, help='max_num_trunction')
    parser.add_argument('--reduction_ratio', type=float, default=0.778, help='retained_ratio')
    parser.add_argument('--pivot_image_token', type=int, default=4, help='pivot_image_token')
    parser.add_argument('--pivot_text_token', type=int, default=4, help='pivot_text_token')
    parser.add_argument('--retain_token_num_for_llava_next', type=int, default=320, help='retain_token_num_for_llava_next')
    args = parser.parse_args()

    eval_model(args)
