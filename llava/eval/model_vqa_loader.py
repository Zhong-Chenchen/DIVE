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
from torch.utils.data import Dataset, DataLoader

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


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config, args):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        image_path = os.path.join(self.image_folder, image_file)
        if not os.path.isfile(image_path):
            raise FileNotFoundError(
                f"Missing image for question_id={line.get('question_id')} "
                f"(row {index}): {image_path}"
            )
        qs = line["text"]
        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs
        if '1.6' in get_model_name_from_path(args.model_path) and args.is_textvqa:  # TODO: eval for llava-1.6, follow https://github.com/haotian-liu/LLaVA/issues/1326
            qs = qs.split('\n')  # [DEFAULT_IMAGE_TOKEN, question, ocr token, format prompt]
            qs = '\n'.join([qs[0], qs[1], qs[3]])

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = Image.open(image_path).convert('RGB')
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')

        return input_ids, image_tensor, image.size

    def __len__(self):
        return len(self.questions)


def collate_fn(batch):
    input_ids, image_tensors, image_sizes = zip(*batch)
    input_ids = torch.stack(input_ids, dim=0)
    image_tensors = torch.stack(image_tensors, dim=0)
    return input_ids, image_tensors, image_sizes


# DataLoader
def create_data_loader(questions, image_folder, tokenizer, image_processor, model_config, args, batch_size=1, num_workers=None):
    assert batch_size == 1, "batch_size must be 1"
    if num_workers is None:
        num_workers = args.num_workers
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config, args)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)
    return data_loader


def validate_image_paths(questions, image_folder):
    """Fail fast, with a row-level message, before any model weights are loaded."""
    missing = []
    for row, line in enumerate(questions):
        image_path = os.path.join(image_folder, line["image"])
        if not os.path.isfile(image_path):
            missing.append((row, line.get("question_id"), image_path))
    if missing:
        preview = "\n".join(
            f"  row={row} question_id={qid} path={path}" for row, qid, path in missing[:10]
        )
        more = "" if len(missing) <= 10 else f"\n  ... and {len(missing) - 10} more"
        raise FileNotFoundError(
            f"{len(missing)} image(s) referenced by the question file do not exist under "
            f"{image_folder!r}:\n{preview}{more}"
        )


def eval_model(args):
    # Reproducibility: seed before anything else touches RNG state.
    set_seed(args.seed)

    with open(os.path.expanduser(args.question_file), "r", encoding="utf-8") as f:
        questions = [json.loads(q) for q in f]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    # Row-level pre-flight check so a bad data root fails in seconds, not after
    # the model is loaded and half the answers are written.
    image_folder = os.path.expanduser(args.image_folder)
    validate_image_paths(questions, image_folder)

    answers_file = os.path.expanduser(args.answers_file)
    answer_dir = os.path.dirname(answers_file)
    if answer_dir:
        os.makedirs(answer_dir, exist_ok=True)

    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name, attn_implementation=args.attn_implementation)

    configure_DIVE(model, args)

    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'
        print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

    gen_kwargs = {
        "do_sample": True if args.temperature > 0 else False,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens,
        "use_cache": True,
    }
    # Defaults are greedy; warn when sampling is turned on without also
    # truncating the distribution, because those runs are not reproducible
    # across machines even with the same seed.
    if args.temperature > 0 and args.top_p >= 1.0:
        print("WARNING: temperature > 0 with top_p >= 1.0 samples from the full "
              "distribution; results are seed-dependent and not comparable to "
              "greedy runs. Pass --top_p 0.9 (etc.) or --temperature 0.")
    print(f"[generation] {gen_kwargs} seed={args.seed} num_workers={args.num_workers}")

    data_loader = create_data_loader(questions, image_folder, tokenizer, image_processor, model.config, args)

    ans_file = open(answers_file, "w", encoding="utf-8")
    try:
        for (input_ids, image_tensor, image_sizes), line in tqdm(zip(data_loader, questions), total=len(questions)):
            idx = line["question_id"]
            cur_prompt = line["text"]

            input_ids = input_ids.to(device='cuda', non_blocking=True)
            if '1.6' in model_name: # TODO: eval for llava-1.6 (llava-next)
                text_length = input_ids.shape[-1] - 1
                model.config.text_length = text_length

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor.to(dtype=torch.float16, device='cuda', non_blocking=True),
                    image_sizes=image_sizes,
                    **gen_kwargs)

            outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            # LLaVA's generate returns prompt + generated tokens, so the number of
            # newly generated tokens is the difference in sequence lengths.
            n_output_tokens = int(max(0, output_ids.shape[-1] - input_ids.shape[-1]))

            ans_id = shortuuid.uuid()
            # metadata is additive: callers that only read question_id/text are
            # unaffected, and downstream tooling can recover the exact decoding
            # configuration from the answers file itself.
            ans_file.write(json.dumps({"question_id": idx,
                                       "prompt": cur_prompt,
                                       "text": outputs,
                                       "answer_id": ans_id,
                                       "model_id": model_name,
                                       "metadata": {"seed": args.seed,
                                                    "gen_kwargs": gen_kwargs,
                                                    "num_output_tokens": n_output_tokens}}) + "\n")
            ans_file.flush()
    finally:
        ans_file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0.0 (default) = greedy decoding, which is what the eval scripts and the paper use; > 0 enables sampling")
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="answer budget; the benchmark scripts pass this explicitly (GQA/MME/SQA 16, POPE/OCRBench 128, TextVQA/VizWiz 1024)")
    # Greedy decoding (temperature 0) is deterministic, but seeding keeps
    # sampling runs and any nondeterministic kernel behaviour reproducible too.
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader workers; 0 (default) keeps image loading in the main process so a missing image raises one clear row-level error. Rows are always emitted in question-file order because shuffle=False")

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
    parser.add_argument('--is_textvqa', default=False, action='store_true', help='is_textvqa')
    args = parser.parse_args()

    eval_model(args)
