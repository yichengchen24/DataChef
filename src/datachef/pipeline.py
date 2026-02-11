import json
import os

from datasets import Dataset
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from datachef.config import get_settings
from datachef.utils.files import get_code_files_from_directory, get_data_from_directory
from datachef.utils.sampler import random_select
from datachef.planner import APIPlanner
from datachef.coder import APICoder
from datachef.verifier.code.code_pass_verifier import CodePassVerifier
from datachef.verifier.data.data_verifier import DataVerifier


def format_ok(sample) -> bool:
    if not isinstance(sample, dict):
        return False
    dlg = sample.get('dialogs')
    return isinstance(dlg, list) and len(dlg) >= 2


def aggregate_rewards(all_sample_rewards, method: str = 'valid_avg'):
    
    n_plans = len(all_sample_rewards[0])
    final_rewards = []
    
    for plan_idx in range(n_plans):
        
        plan_rewards = [sample_rewards[plan_idx] for sample_rewards in all_sample_rewards]
        
        if method == 'max':
            final_reward = max(plan_rewards)
        elif method == 'mean':
            final_reward = sum(plan_rewards) / len(plan_rewards)
        elif method == 'top_k_avg':
            k = min(2, len(plan_rewards))
            sorted_rewards = sorted(plan_rewards, reverse=True)[:k]
            final_reward = sum(sorted_rewards) / len(sorted_rewards)
        elif method == 'valid_avg':
            valid_rewards = [reward for reward in plan_rewards if reward >= 0]
            if len(valid_rewards):
                final_reward = sum(valid_rewards) / len(valid_rewards)
            else:
                final_reward = max(plan_rewards)
        else:
            final_reward = max(plan_rewards)
        
        final_rewards.append(final_reward)
        
        print(f"Plan {plan_idx}: samples={[f'{r:.3f}' for r in plan_rewards]}, "
                f"{method}={final_reward:.4f}")
    
    return final_rewards


def data_verify(idx, plan, data_list, max_num: int = 100, verbose: bool = True):
    
    # code check
    if not data_list:
        if verbose:
            print(f"Plan {idx}: code failed -> reward=-0.3")
        return -0.3
    
    # data format check
    valid_data_list = []
    for d in data_list:
        if format_ok(d):
            valid_data_list.append(d)
    if len(valid_data_list) < 0.5 * len(data_list):
        if verbose:
            print(f"Plan {idx}: format invalid -> reward=-0.1")
        return -0.1
    
    # data verify
    try:
        task_description = plan['task']['description'] + plan['task']['benchmark']['description']
        data_verifier = DataVerifier(task_description=task_description)
        if len(valid_data_list) > max_num:
            valid_data_list = random_select(valid_data_list, select_num=max_num, random_seed=42)
        dataset = Dataset.from_list(valid_data_list)
        reward, _ = data_verifier.process(dataset)
        if verbose:
            print(f"Plan {idx}: reward={reward:.4f}")
        return reward
    except Exception as e:
        if verbose:
            print(f"Plan {idx} verification failed: {e}")
        return -0.1

    
def evaluate_plans(
    plan_list: list,
    plan_model: str,
    code_model: str,
    code_dir: str,
    code_verifier_results_dir: str = '',
    timeout: int = 300,
    max_workers: int = 8,
    no_code: bool = False,
    no_code_verify: bool = False,
    no_data_verify: bool = False,
    data_max_num: int = 100,
    verbose: bool = True,
):
    rewards = []
    ids = [p['id'] for p in plan_list]
    st, ed = min(ids), max(ids) + 1
    
    # 1. Code Generation
    if not no_code:
        coder = APICoder(model=code_model, code_dir=code_dir)
        results = coder.generate_code_list(plan_list)
    
    # 2. Code Verify
    if not no_code_verify:
        code_verifier = CodePassVerifier(timeout=timeout, max_workers=max_workers)
        code_files = get_code_files_from_directory(code_dir, st=st, ed=ed)
        results = code_verifier.process(code_files)
        if code_verifier_results_dir:
            os.makedirs(code_verifier_results_dir, exist_ok=True)
            code_verifier_results_path = os.path.join(code_verifier_results_dir, f"execution-report-{plan_model}-{code_model}-{st}-{ed}.jsonl")
            with open(code_verifier_results_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
    
    # 3. Data Verify
    if not no_data_verify:
        dataset_list = get_data_from_directory(base_dir=code_dir, st=st, ed=ed)
        tasks = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for idx, (plan, data_list) in enumerate(zip(plan_list, dataset_list)):
                fut = ex.submit(data_verify, idx, plan, data_list, data_max_num, verbose)
                tasks.append((idx, fut))
            tmp = [None] * len(tasks)
            for idx, fut in tasks:
                tmp[idx] = fut.result()
        
        rewards = tmp
    
    return rewards

    
def run_pipeline(
    input_data_path: str,
    plan_model: Optional[str],
    code_model: Optional[str],
    plan_dir: str,
    base_code_dir: str,
    code_verifier_results_dir: str,
    data_verifier_results_dir: str,
    timeout: int = 300,
    max_workers: int = 8,
    parse_reasoning: bool = False,
    no_plan: bool = False,
    no_eval: bool = False,
    no_code: bool = False,
    no_code_verify: bool = False,
    no_data_verify: bool = False,
    sample_num: int = 3,
):
    settings = get_settings()
    plan_model = plan_model or settings.planner_default_model
    code_model = code_model or settings.coder_default_model
    if not plan_model:
        raise ValueError("Planner model is not set. Provide plan_model or set planner_default_model.")
    if not code_model:
        raise ValueError("Coder model is not set. Provide code_model or set coder_default_model.")

    # 1. Plan Generation
    if not no_plan:
        print("Starting plan generation...")
        
        planner = APIPlanner(model=plan_model, parse_reasoning=parse_reasoning)
            
        with open(input_data_path, 'r') as f:
            input_data_list = [json.loads(line.strip()) for line in f]
        
        results = planner.plan_list(input_data_list)
        
        os.makedirs(plan_dir, exist_ok=True)
        plan_path = os.path.join(plan_dir, f"{plan_model}-{code_model}.jsonl")
        with open(plan_path, 'w', encoding='utf-8') as f:
            for iobj in input_data_list:
                ret = [j for j in results if j['id'] == iobj['id']][0]
                iobj['reasoning'] = ret['reasoning']
                iobj['response'] = ret['response']
                f.write(json.dumps(iobj, ensure_ascii=False) + "\n")
        
        print(f"Plans saved to: {plan_path}")
    
    # 2. Evaluation
    if not no_eval:
        # load plans
        plan_path = os.path.join(plan_dir, f"{plan_model}-{code_model}.jsonl")
        with open(plan_path, 'r') as f:
            plan_list = [json.loads(line.strip()) for line in f]
        
        batch_rewards = []
        for i in range(sample_num):
            # code_dir = f'data/code/code-by-{code_model}/{plan_model}/sample{i}'
            code_dir = f'{base_code_dir}/sample{i}'
            os.makedirs(code_dir, exist_ok=True)
            rewards = evaluate_plans(
                plan_list=plan_list,
                code_dir=code_dir,
                plan_model=plan_model,
                code_model=code_model,
                timeout=timeout,
                max_workers=max_workers,
                code_verifier_results_dir=code_verifier_results_dir,
                no_code=no_code,
                no_code_verify=no_code_verify,
                no_data_verify=no_data_verify,
            )
            batch_rewards.append(rewards)
            os.makedirs(data_verifier_results_dir, exist_ok=True)
            data_verifier_results_path = os.path.join(data_verifier_results_dir, f'score-{plan_model}-{code_model}-sample{i}.json')
            with open(data_verifier_results_path, 'w', encoding='utf-8') as f:
                json.dump(rewards, f, ensure_ascii=False, indent=4)
            valid = [r for r in rewards if r is not None and r >= 0]
            valid_avg = sum(valid) / len(valid) if valid else 0.0
            print(f"sample{i} batch rewards saved: {data_verifier_results_path}")
            print(f"sample{i} valid reward avg: {valid_avg:.4f}, valid reward num: {len(valid)}")
            
        final_rewards = aggregate_rewards(batch_rewards)
        data_verifier_results_path = os.path.join(data_verifier_results_dir, f'score-{plan_model}-{code_model}-final.json')
        with open(data_verifier_results_path, 'w', encoding='utf-8') as f:
            json.dump(final_rewards, f, ensure_ascii=False, indent=4)
        valid = [r for r in final_rewards if r is not None and r >= 0]
        valid_avg = sum(valid) / len(valid) if valid else 0.0
        print(f"final batch rewards saved: {data_verifier_results_path}")
        print(f"final valid reward avg: {valid_avg:.4f}, valid reward num: {len(valid)}")
