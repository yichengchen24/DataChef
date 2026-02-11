import torch

from typing import List
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class LocalRM:
    def __init__(
        self,
        model_name: str = "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        device: str = "cuda:0",
    ):
        self.model_name = model_name
        self.device = device
        self.rm = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="flash_attention_2",
            num_labels=1,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def __call__(
        self,
        convs: List,
    ):
        score_list = []
        convs_formatted = []
        for conv in convs:
            conv = self.tokenizer.apply_chat_template(conv, tokenize=False)
            if self.tokenizer.bos_token is not None and conv.startswith(self.tokenizer.bos_token):
                conv = conv[len(self.tokenizer.bos_token):]
            convs_formatted.append(conv)
        for conv in convs_formatted:
            conv_tokenized = self.tokenizer(conv, return_tensors="pt").to(self.device)
            with torch.no_grad():
                score = self.rm(**conv_tokenized).logits[0][0].item()
            score_list.append(score)
        assert len(score_list) == len(convs), f"Expected {len(convs)} scores, got {len(score_list)}"
        return score_list
    