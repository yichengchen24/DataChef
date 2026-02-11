import os
import gc
import torch

from loguru import logger
from tqdm import tqdm
from math import exp
from typing import List, Optional
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM


PAD_TOKEN_LABEL_ID = torch.nn.CrossEntropyLoss().ignore_index
FORCE_RESET = False

class LocalPPL:
    def __init__(
        self,
        model_name: str = 'openai-community/gpt2',
        use_auth_token: bool = False,
        max_length: int = None,
        num_gpus: int = None,
        torch_dtype = None,
        device_map: str = None,
        trust_remote_code: bool = True,
        low_cpu_mem_usage: bool = False,
        offload_folder: str = None,
        attn_implementation: str = None,
        hf_cache_dir: str = '~/.cache/huggingface/hub',
    ):
        hf_cache_dir = os.path.expanduser(hf_cache_dir)
        params = {
            'local_files_only': True if hf_cache_dir else False,
            'use_auth_token': use_auth_token,
            'trust_remote_code': trust_remote_code,
        }
        if hf_cache_dir is not None:
            params["cache_dir"] = hf_cache_dir
        if offload_folder is not None:
            params["offload_folder"] = offload_folder
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **params)
        self.config = AutoConfig.from_pretrained(model_name, **params)
        
        params.update({"config": self.config, "low_cpu_mem_usage": low_cpu_mem_usage})
        if torch_dtype is not None:
            params['torch_dtype'] = torch_dtype
        if device_map is not None:
            params['device_map'] = device_map
        if attn_implementation is not None:
            params['attn_implementation'] = attn_implementation
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **params)
        
        self.pad_token_initialized = False
        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({'pad_token': "<<PAD>>"})
            self.model.resize_token_embeddings(len(self.tokenizer))
            self.pad_token_initialized = True
            
        if max_length is None:
            self.max_length = None
        else:
            self.max_length = max_length if max_length is not None else self.tokenizer.model_max_length
            assert self.max_length <= self.tokenizer.model_max_length, f"{self.max_length} > {self.tokenizer.model_max_length}"
        
        # loss function
        self.loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        
        # GPU setup
        self.device = self.model.device
        if device_map is None:
            num_gpus = torch.cuda.device_count() if num_gpus is None else num_gpus
            if num_gpus == 1:
                self.model.to('cuda')
                self.device = self.model.device
            elif num_gpus > 1:
                self.model = torch.nn.DataParallel(self.model)
                self.model.to('cuda')
                self.device = self.model.module.device
        self.model.eval()
        logger.info(f'\t * model is loaded on: {self.device}')
    
    def _tokenize(self, texts, pad_to_max: bool):
        if pad_to_max and (self.max_length is not None):
            return self.tokenizer(
                texts,
                max_length=self.max_length,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )
        else:
            return self.tokenizer(
                texts,
                truncation=True,
                padding=True,
                return_tensors='pt'
            )
            
    def get_perplexity(
        self,
        input_texts: str | List[str],
        batch_size: int = None,
        prefix_texts: Optional[str | List[str]] = None
    ):
        # batch preparation
        single_input = isinstance(input_texts, str)
        input_texts = [input_texts] if single_input else list(input_texts)
        
        if prefix_texts is not None:
            if isinstance(prefix_texts, str):
                prefix_texts = [prefix_texts] * len(input_texts) if not single_input else [prefix_texts]
            else:
                assert len(prefix_texts) == len(input_texts), \
                    "prefix_texts must be the same length as input_texts."
        
        batch_size = len(input_texts) if batch_size is None else batch_size
        batch_id = list(range(0, len(input_texts), batch_size)) + [len(input_texts)]
        batch_id = list(zip(batch_id[:-1], batch_id[1:]))
        
        loss_list = []
        with torch.no_grad():
            for s, e in tqdm(batch_id):
                # tokenize full inputs
                pad_to_max = (self.max_length is not None)
                model_inputs = self._tokenize(input_texts[s:e], pad_to_max=pad_to_max)
                if 'token_type_ids' in model_inputs:
                    model_inputs.pop('token_type_ids')
                
                # move to device
                model_inputs = {k: v.to(self.device) for k, v in model_inputs.items()}
                output = self.model(**model_inputs)
                logits = output['logits']
                if self.pad_token_initialized:
                    logits = logits[:, :, :-1]
                
                # labels
                labels = model_inputs['input_ids'].clone()
                labels[labels == self.tokenizer.pad_token_id] = PAD_TOKEN_LABEL_ID
                
                shift_logits = logits[..., :-1, :].contiguous()  # [B, L-1, V]
                shift_labels = labels[:, 1:].contiguous()  # [B, L-1]
                
                valid_mask = (shift_labels != PAD_TOKEN_LABEL_ID)
                
                if prefix_texts is not None:
                    pref_slice = prefix_texts[s:e]
                    pref_tok = self._tokenize(pref_slice, pad_to_max=pad_to_max)
                    prefix_lens = pref_tok['attention_mask'].sum(dim=1).to(self.device)  # shape: [B]
                    max_shift_len = shift_labels.size(1)  # L-1
                    prefix_lens = torch.clamp(prefix_lens, min=0, max=max_shift_len)
                    
                    for i in range(valid_mask.size(0)):
                        k = int(prefix_lens[i].item())
                        if k > 0:
                            valid_mask[i, :k] = False
                            
                # compute loss
                loss_flat = self.loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1)
                ).view(shift_labels.size())
                
                masked_loss = loss_flat * valid_mask
                valid_counts = valid_mask.sum(dim=-1)
                
                valid_counts = torch.clamp(valid_counts, min=1)

                loss = masked_loss.sum(dim=-1) / valid_counts  # shape: [B]
                loss_list += loss.detach().cpu().tolist()
                
                if FORCE_RESET:
                    del model_inputs
                    del loss
                    del output
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        
        ppl = [exp(i) for i in loss_list]
        return ppl[0] if single_input else ppl
    

if __name__ == '__main__':
    scorer = LocalPPL()
    text = [
        'I dropped my laptop on my knee, and someone stole my coffee. I am happy.',
        'I dropped my laptop on my knee, and someone stole my coffee. I am sad.'
    ]
    print("Corpus PPL:", scorer.get_perplexity(text))

    prompt = "I dropped my laptop on my knee, and someone stole my coffee."
    outputs = [" I am happy.", " I am sad."]
    full = [prompt + o for o in outputs]
    prefixes = [prompt, prompt]
    print("Output-only PPL:", scorer.get_perplexity(full, prefix_texts=prefixes))
    