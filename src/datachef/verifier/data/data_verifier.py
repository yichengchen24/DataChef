import asyncio
import copy

from rich.progress import track
from datasets import Dataset

from datachef.config import get_settings
from datachef.utils.llm import APILLM
from datachef.utils.parser import parse_judgment


DATA_VERIFIER_TEMPLATE = """As a grading expert, your task is to determine whether the candidate's response matches the question and to assess the sample's usefulness for the specified task. Follow these evaluation guidelines precisely:

Evaluation Protocol:
1. Validity Check:
   - Reject questions that are:
     * INCOMPLETE (cut off mid-sentence or otherwise unfinished)
     * REPETITIVE (loops or obvious repetition without new content)
     * NOT_ENOUGH_INFO (missing essential information to be answerable)
   - Reject answers that are:
     * INCOMPLETE (cut off mid-sentence or otherwise unfinished)
     * REPETITIVE (loops or obvious repetition without new content)
     * REFUSAL (e.g., "I cannot answer/provide/assess...")
     * IRRELEVANT (does not address the question)
   - For invalid cases, classify as \\boxed{{A}} and specify the reason (e.g., \\boxed{{A}} - INCOMPLETE).
   
2. Format Check:
   - Ensure the answer follows any explicit output-format requirements stated or implied by the question (e.g., single choice, boxed answer, numerical value, JSON schema, tool-call trace).
   - If no explicit format is required, pass the format check (explanations are allowed unless explicitly disallowed).
   - If the answer violates explicit format requirements, classify as \\boxed{{B}} - FORMAT_ERROR.

3. Correctness Check:
   - Re-generate a concise reference answer to the question and compare it only with the candidate’s final answer (ignore extraneous explanations unless the format requires them).
   - For multi-part questions, require all required parts to be correct; partial correctness → \\boxed{{C}}.
   - For numerical answers, treat as equivalent if equal under the stated or commonly accepted rounding/precision.
   - If mismatched with the reference answer → \\boxed{{C}} - INCORRECT.

4. Task-Alignment Check (Training-Suitability):
   - Decide whether the entire sample (question + answer) is useful for training the specified task.
     * Scope Fit: The question targets the capabilities the task trains (domain, skill, reasoning depth, style).
     * Learnable Signal: The answer provides clear, correct, and task-relevant supervision (structure/content is usable for learning).
     * I/O Contract Impact:
       - Beneficial or benign I/O drift (ALIGN): The sample deviates mildly from the task’s I/O style but still teaches the target mapping without causing the model to fail the task interface. Examples: short answer + brief rationale when the task expects short answer; multiple-choice task with answer letter plus a concise rationale when the task either permits or can ignore rationale.
       - Fatal I/O mismatch (MISMATCH): The sample conflicts with the task interface in a way likely to make models fail at inference. Examples: task requires rationale-suppressed final boxed letter but the sample only provides a long essay with no unambiguous final choice; task requires strict JSON/tool-call and the sample lacks required fields/keys or invents incompatible schema; task expects single numeric output but the sample provides ranges/text without a canonical extractable value.
   - If the sample would introduce harmful noise or cause interface failure (fatal I/O mismatch, non-learnable supervision) → \\boxed{{D}} - TASK_MISMATCH.
   - If the sample is training-suitable (scope fit + learnable signal, and I/O drift—if any—is benign) → \\boxed{{E}} - PASS. 
   
Grading Scale:
\\boxed{{A}} - INVALID:
   - Fails validity criteria above (must specify: INCOMPLETE/REPETITIVE/REFUSAL/IRRELEVANT/NOT_ENOUGH_INFO)

\\boxed{{B}} - FORMAT_ERROR:
   - Fails format check above

\\boxed{{C}} - INCORRECT:
   - Deviates from the re-generated reference answer (including partial correctness on multi-part questions)

\\boxed{{D}} - TASK_MISMATCH:
   - Fails task-alignment check above

\\boxed{{E}} - PASS:
   - Pass all checks above
    
Execution Steps and Output Formats:

Analysis step by step: [
Thoroughly evaluate the candidate's response and the question including:
(1) Validity Check on question and answer. If invalid → \\boxed{{A}} with reason.
(2) Format Check. If violated → \\boxed{{B}}.
(3) Correctness check: re-generate reference answer and compare with candidate's final answer. If mismatched → \\boxed{{C}}.
(4) Task-Alignment Check (Training-Suitability). If misaligned or harmful → \\boxed{{D}}.
(5) If all checks passed → \\boxed{{E}}.
First perform a validity check on both the question and the answer. If either is invalid, immediately classify as \\boxed{{A}} with the corresponding type.
]
Final Judgment: \\boxed{{A/B/C/D/E}} - <INCOMPLETE/REPETITIVE/REFUSAL/IRRELEVANT/NOT_ENOUGH_INFO/FORMAT_ERROR/INCORRECT/TASK_MISMATCH/PASS>

Here is your task.
<Task Description Begin>
{task_description}
<Task Description End>

<Original Question Begin>
{question}
<Original Question End>

<Original Answer Begin>
{llm_response}
<Original Answer End>

Analysis step by step and Final Judgment:
"""


class DataVerifier:
    
    def __init__(
        self,
        task_description: str= "",
    ):
        self.task_description = task_description
        settings = get_settings()
        cfg = settings.data_verifier
        if not cfg.model:
            raise ValueError("DataVerifier model is not set. Configure data_verifier.model.")
        self.verifier = APILLM(
            model=cfg.model,
            max_concurrency=cfg.max_concurrency,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            try_num=cfg.try_num,
        )
    
    async def verify(self, idx, sample: dict):
        question = next((i['content'] for i in sample['dialogs'] if i['role'] == 'system'), "") + next((i['content'] for i in sample['dialogs'] if i['role'] == 'user'), "")
        llm_response = next((i['content'] for i in sample['dialogs'] if i['role'] == 'assistant'), "")
        raw_output = await self.verifier([{
            "role": "user", 
            "content": DATA_VERIFIER_TEMPLATE.format(task_description=self.task_description, question=question, llm_response=llm_response)
        }])
        
        try:
            judgement = parse_judgment(raw_output)
        except:
            judgement = "Parse Error"
            raw_output = ""
            
        return idx, {"judgement": judgement, "output": raw_output}
    
    async def verify_dataset(self, dataset: Dataset):
        tasks = [self.verify(idx, sample) for idx, sample in enumerate(dataset)]
        results = []
        for fut in track(asyncio.as_completed(tasks), total=len(tasks), description="Verifying..."):
            results.append(await fut)
        results.sort(key=lambda x: x[0])
        flat = [i[1] for i in results]
        verified_dataset = []
        for i, sample in enumerate(dataset):
            new_sample = copy.deepcopy(sample)
            new_sample['data_verifier'] = flat[i]
            verified_dataset.append(new_sample)
        return Dataset.from_list(verified_dataset)
    
    async def process_async(self, dataset: Dataset):
        verified_dataset = await self.verify_dataset(dataset)
        # A_p = sum(1 for sample in verified_dataset if sample['data_verifier']['judgement'] == 'A') / len(verified_dataset)
        # B_p = sum(1 for sample in verified_dataset if sample['data_verifier']['judgement'] == 'B') / len(verified_dataset)
        # C_p = sum(1 for sample in verified_dataset if sample['data_verifier']['judgement'] == 'C') / len(verified_dataset)
        D_p = sum(1 for sample in verified_dataset if sample['data_verifier']['judgement'] == 'D') / len(verified_dataset)
        E_p = sum(1 for sample in verified_dataset if sample['data_verifier']['judgement'] == 'E') / len(verified_dataset)
        # accuracy = -0.655 * A_p - 1.227 * B_p + 0.662 * D_p + 1.973 * E_p # (-65.5) * A + (-122.7) * B + (66.2) * D + (197.3) * E
        accuracy = E_p + 0.4 * D_p
        return accuracy, verified_dataset
    
    def process(self, dataset: Dataset):
        return asyncio.run(self.process_async(dataset))
    
