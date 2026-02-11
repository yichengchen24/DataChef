import argparse
from typing import List, Optional

from datachef.config import get_settings
from datachef.pipeline import run_pipeline


EVAL_CONFIG = {
    "test": {
        "name": "test",
        "input_data_path": "data/input/test.jsonl",
        "plan_dir": "data/plan/test",
        "code_verifier_results_dir": "data/code-verifier/test",
        "data_verifier_results_dir": "data/data-verifier/test",
        "sample_num": 32,
    },
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DataChef evaluation CLI")
    parser.add_argument("--config", type=str, default="test")
    parser.add_argument("--plan_model", type=str, default=None)
    parser.add_argument("--code_model", type=str, default=None)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--parse_reasoning", action="store_true")
    parser.add_argument("--no_plan", action="store_true")
    parser.add_argument("--no_eval", action="store_true")
    parser.add_argument("--no_code", action="store_true", help="skip code generation")
    parser.add_argument("--no_code_verify", action="store_true", help="skip code verify")
    parser.add_argument("--no_data_verify", action="store_true", help="skip data verify")
    parser.add_argument("--st", type=int, default=0)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    settings = get_settings()
    plan_model = args.plan_model or settings.planner_default_model
    code_model = args.code_model or settings.coder_default_model
    if not plan_model:
        raise ValueError("Planner model is not set. Provide --plan_model or set planner_default_model.")
    if not code_model:
        raise ValueError("Coder model is not set. Provide --code_model or set coder_default_model.")

    cfg = EVAL_CONFIG.get(args.config)
    if not cfg:
        raise ValueError(f"Unknown config '{args.config}'. Available: {', '.join(EVAL_CONFIG)}")

    for i in range(cfg["sample_num"]):
        current_run = i + args.st
        run_pipeline(
            input_data_path=cfg["input_data_path"],
            plan_model=plan_model,
            code_model=code_model,
            plan_dir=f"{cfg['plan_dir']}/run{current_run}",
            base_code_dir=f"data/code/code-by-{code_model}-{cfg['name']}/{plan_model}/run{current_run}",
            code_verifier_results_dir=f"{cfg['code_verifier_results_dir']}/run{current_run}",
            data_verifier_results_dir=f"{cfg['data_verifier_results_dir']}/run{current_run}",
            timeout=args.timeout,
            max_workers=args.max_workers,
            parse_reasoning=args.parse_reasoning,
            no_plan=args.no_plan,
            no_eval=args.no_eval,
            no_code=args.no_code,
            no_code_verify=args.no_code_verify,
            no_data_verify=args.no_data_verify,
            sample_num=1,
        )


if __name__ == "__main__":
    main()
