import re
import copy
import asyncio

from rich.progress import track
from datasets import Dataset
from typing import Callable

from aidp.ops.base_op import Evaluator
from aidp.utils.llm import APILLM
from aidp.config import settings

PROMPT = """As a grading expert, your task is to determine whether the candidate's response matches the question and to assess the sample's usefulness for the specified task. Follow these rules strictly.

You must evaluate against BOTH the user-provided evaluation protocol AND the core checks.

====================
Task Description
====================
{task_description}

====================
User-provided Evaluation Protocol
====================
{evaluation_protocol}

====================
Core Checks
====================
1) Validity Check (Question & Answer):
   Reject if the question or the answer is:
   - INCOMPLETE (cut off / unfinished)
   - REPETITIVE (loops without new content)
   - NOT_ENOUGH_INFO (missing key info to be answerable)
   - REFUSAL (e.g., “I cannot answer/provide…”)
   - IRRELEVANT (does not address the question)

2) Format Check:
   Ensure the answer follows any explicit output-format requirements from the question, the task description, OR the evaluation protocol (e.g., single choice, boxed final, numeric only, strict JSON/tool-call schema).
   Explanations are allowed only if not disallowed by those requirements.

3) Correctness Check:
   Re-generate a concise reference answer and compare ONLY with the candidate’s final required output (ignore extra text unless the format requires it).
   For multi-part questions, all required parts must be correct; partial correctness counts as not fully correct.
   For numeric answers, accept equality under stated/common rounding/precision.

4) Task & Protocol Alignment:
   Judge if the (question + answer) is useful for **training** the specified task AND conforms to {evaluation_protocol}.
   Consider:
     - Scope Fit (domain/skill/reasoning/style matches task)
     - Learnable Signal (clear, correct, usable supervision)
     - I/O Style Compliance (interfaces/formats expected by task/protocol)
     - I/O Drift Impact:
       * Benign drift: minor extras that don’t break the interface
       * Fatal mismatch: will cause interface failure (e.g., missing required JSON keys; only essay when a single boxed letter is required)

====================
Scoring Rubric (1–5)
====================
Tie-breaking rule: If multiple conditions apply, assign the **lowest** applicable score.

\\boxed{{1}} — FAIL (Hard Fail)
   - Fails Validity OR Format **completely**, OR
   - The content is **completely incorrect**, OR
   - **Completely** violates the user’s evaluation protocol (critical requirements unmet).
   - Not usable for training.

\\boxed{{2}} — WEAK (Partial Fail / Misaligned)
   - **Partial** failure on Validity or Format (still judgeable but flawed), OR
   - **Partially** correct (major parts wrong/missing), OR
   - **Not aligned** with the task (scope/style/I-O) in a way that harms training, OR
   - **Partial** violation of the evaluation protocol.
   - Not usable for training as-is.

\\boxed{{3}} — MIXED (Significant Issues Remain)
   - Passes Validity and basic Format, but correctness is mixed with **significant** errors/omissions, OR
   - **Moderate** protocol misalignment (non-trivial deviation that risks noise), OR
   - Learnable but would require **substantial** fixes/normalization.
   - Borderline for training; needs significant repair.

\\boxed{{4}} — GOOD (Minor Issues Only)
   - Correct and aligned overall; only **minor** benign deviations (e.g., brief extra rationale, small typos, trivially different but extractable format), AND
   - Substantially follows the evaluation protocol.
   - Usable for training with **light** normalization.

\\boxed{{5}} — EXCELLENT (Training-Ready)
   - Fully passes all core checks, AND
   - **Completely** conforms to the evaluation protocol and task requirements, with no harmful drift.
   - Directly usable as high-quality training data.

====================
Execution & Output
====================
Analysis step by step: [
(1) Validity Check result (list concrete findings).
(2) Format Check result against the question/task/evaluation protocol.
(3) Correctness: give a brief reference answer, then compare with the candidate’s final required output.
(4) Task & Protocol Alignment: scope fit, learnable signal, I/O compliance; indicate any drift and its impact.
(5) Apply the Scoring Rubric and the tie-breaking rule (lowest applicable score).
]

Final Judgment: \\boxed{{1/2/3/4/5}} - <FAIL/WEAK/MIXED/GOOD/EXCELLENT> - <key reason tags: INVALID | FORMAT_ERROR | INCORRECT | PARTIAL | MISALIGNED | PROTOCOL_VIOLATION | MINOR_ISSUES | FULLY_PASS>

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


PROMPT_BANK = """As a grading expert, your task is to determine whether the candidate's response matches the question and to assess the sample's usefulness for the specified task. Follow these evaluation guidelines precisely:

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
   
4. Task-Alignment Check:
   - Compare the entire sample (question + answer) against the task description to decide if it is useful for training that task.
   - Consider: 
     * Scope fit: the question targets the capabilities the task trains (domain, skill, reasoning depth, style).
     * Supervision quality: the answer provides learnable, task-relevant signal (correct structure/content).
     * I/O style compliance: adheres to task-required input/output style (e.g., short answer, rationale-suppressed, tool-call format, JSON schema).
   - If misaligned or harmful/noisy for the task, classify as \\boxed{{D}} - TASK_MISMATCH; if matched → \\boxed{{E}} - PASS.
   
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


def parse_judgment(judgment_str: str) -> str:
    # First try to find the exact \boxed{letter} pattern
    boxed_matches = re.findall(r'boxed{([1-5])}', judgment_str)
    if boxed_matches:
        return boxed_matches[-1]
    
    # Directly return the judgment if it is A, B, C, D, or E
    if judgment_str in ["1", "2", "3", "4", "5"]:
        return judgment_str
    else:
        final_judgment_str = judgment_str.split("Final Judgment:")[-1]
        matches = re.findall(r'\(([1-5])\)*', final_judgment_str)
        if matches:
            return matches[-1]
        matches = re.findall(r'([1-5])', final_judgment_str)
        if matches:
            return matches[-1]
        return ""
    
    
class LLMEvaluator(Evaluator):
    def __init__(
        self,
        query_map: Callable[[dict], str],
        response_map: Callable[[dict], str],
        model_name: str = "gpt-oss-120b",
        task_description: str = "",
        evaluation_protocol: str = "",
    ):
        self.model_name = model_name
        self.task_description = task_description
        self.evaluation_protocol = evaluation_protocol
        self.query_map = query_map
        self.response_map = response_map
        self.verifier = APILLM(
            model_name=model_name,
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            max_concurrency=96,
            max_tokens=9048,
            temperature=0.0,
            top_p=settings.model_top_p,
            try_num=3,
        )
    
    async def verify(self, idx: int, sample: dict):
        question = self.query_map(sample)
        llm_response = self.response_map(sample)
        try:
            raw_output = await self.verifier([{
                "role": "user", 
                "content": PROMPT.format(task_description=self.task_description, evaluation_protocol=self.evaluation_protocol, question=question, llm_response=llm_response)
            }])
        except:
            raw_output = ""
        
        try:
            judgement = parse_judgment(raw_output)
            judgement = 0.0 if judgement == "" else float(judgement)
        except:
            judgement = 0.0
            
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
            new_sample['llm_score'] = flat[i]['judgement']
            # new_sample['llm_output'] = flat[i]['output']
            verified_dataset.append(new_sample)
        return Dataset.from_list(verified_dataset)
    
    def process(self, dataset: Dataset):
        return asyncio.run(self.verify_dataset(dataset))
    

def score_dataset_with_llm(
    dataset: Dataset,
    query_map: Callable[[dict], str],
    response_map: Callable[[dict], str],
    task_description: str,
    evaluation_protocol: str,
) -> Dataset:
    """
    Evaluate dataset with an LLM grader.
    
    For each sample, the grader examines the query and the response under the provided `task_description` and `evaluation_protocol`, and returns a final score 1-5.
    
    Note: Limited by the inference speed, please limit the size of input dataset smaller than 10000.
    You can use `select_by_random` to sample the dataset at first.
    
    Args:
        dataset (Dataset): The input dataset to be evaluated.
        query_map (Callable[[dict], str]): A function that extracts the "question" text from each sample, e.g., `lambda x: next((i['content'] for i in x['dialogs'] if i['role'] == 'system'), "") + next((i['content'] for i in x['dialogs'] if i['role'] == 'user'), "")` or any custom serializer that returns `str`.
        response_map (Callable[[dict], str]): A function that extracts the candidate's "answer"/"response" text from each sample, e.g., `lambda x: next((i['content'] for i in x['dialogs'] if i['role'] == 'assistant'), "")`, returning `str`.
        task_description (str): A concise description of the target task, optionally including an example.
        evaluation_protocol (str): Evaluation protocol used to evaluate the data samples.
    
    Returns:
        Dataset: A new dataset with an additional column `'llm_score'` containing a score of 1-5 for each sample.

    Examples:
    
    ```python
    from aidp import score_dataset_with_llm
    
    # Example: evaluate a dataset based on the `question` and `answer` field, along with a concise task description. The task is in the form of multiple-choice questions.
    evaluated_dataset = score_dataset_with_llm(
        dataset,
        query_map=lambda s: s["question"],
        response_map=lambda s: s["answer"],
        test_description="微调 LLM 使其具备 finance 相关的知识。"
        evaluation_protocol="数据样本应该是 1) 选择题格式，可带有选项解析；2) 金融领域相关的。"
    )
    
    # Example: evaluate a dataset based on the `dialogs` field, along with a detailed task description that includes examples under the task.
    evaluated_dataset = score_dataset_with_llm(
        dataset,
        query_map=lambda x: next((i['content'] for i in x['dialogs'] if i['role'] == 'system'), "") + next((i['content'] for i in x['dialogs'] if i['role'] == 'user'), "")
        response_map=lambda x: next((i['content'] for i in x['dialogs'] if i['role'] == 'assistant'), "")
        test_description="微调 LLM 使其具备 law 相关的知识。使用 LawBench 作为评测集。LawBench 经过精心设计，可对大语言模型的法律能力进行精确评估。 模拟了司法认知的三个维度，并选择了20个任务来评估大模型的能力。与一些仅有多项选择题的现有基准相比，LawBench 包含了更多与现实世界应用密切相关的任务类型，如法律实体识别、阅读理解、犯罪金额计算和咨询等。LawBench 数据集包括 20 个不同的任务，涵盖 3 个认知水平：(1)法律知识记忆：大语言模型能否记住必要的法律概念、术语、法条和事实。(2)法律知识理解：大语言模型能否理解法律文本中的实体、事件和关系，从而理解法律文本的意义和内涵。(3)法律知识应用：大语言模型能否正确利用其法律知识、对其进行推理从而解决下游应用中的现实法律任务。Example in LawBench: [{"instruction": "请根据具体场景与问题给出法律依据，只需要给出具体法条内容，每个场景仅涉及一个法条。", "question": "场景:某个地区的三个以上专业农民合作社想要出资设立农民专业合作社联合社，以提高其在市场中的竞争力和规模效应。根据哪条法律，三个以上的农民专业合作社可以出资设立农民专业合作社联合社？", "answer": "根据《农民专业合作社法》第五十六条，三个以上的农民专业合作社在自愿的基础上，可以出资设立农民专业合作社联合社。该联合社应当有自己的名称、组织机构和住所，由联合社全体成员制定并承认的章程，以及符合章程规定的成员出资。"}]"
        evaluation_protocol="数据样本应该是 1) 法律相关的；2) 带有丰富法律知识的、附例子或者法律条文依据。",
    )
    
    # Filter: filter samples with `llm_score` greater than 3
    filtered_dataset = evaluated.filter(lambda x: x['llm_score'] > 3)
    ```
    """
    op = LLMEvaluator(
        query_map=query_map,
        response_map=response_map,
        task_description=task_description,
        evaluation_protocol=evaluation_protocol,
    )
    return op.process(dataset)
