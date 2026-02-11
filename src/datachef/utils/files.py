import json

from pathlib import Path
from typing import List


def get_code_files_from_directory(root_dir: str, st: int = 0, ed: int = 1000) -> List[Path]:
    root_path = Path(root_dir)
    code_files = []
    
    if not root_path.exists():
        print(f"Root not exists: {root_path}")
        return code_files
    
    # find subdirectories with numeric names
    subdirs = []
    for item in root_path.iterdir():
        if item.is_dir() and item.name.isdigit():
            num = int(item.name)
            if st <= num < ed:
                subdirs.append(item)
    
    # sort
    subdirs.sort(key=lambda x: int(x.name))
    
    # collect syn_code.py files
    for subdir in subdirs:
        code_file = subdir / "syn_code.py"
        code_files.append(code_file)
    
    return code_files


def get_data_from_directory(base_dir: str = '', st: int = 0, ed: int = 100) -> List:
    all_data = []
    base_path = Path(base_dir)
    if not base_path.exists():
        return all_data
    
    for i in range(st, ed):
        sub_data = []
        subdir = base_path / str(i)
        processed_dir = subdir / 'data' / 'processed'
        
        if not processed_dir.exists():
            all_data.append(sub_data)
            continue
        
        jsonl_files = list(processed_dir.glob('*.jsonl'))
        for file in jsonl_files:
            if not file.is_file():
                continue
            
            with open(file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            sub_data.append(data)
                        except json.JSONDecodeError as e:
                            print(f"JSONDecodeError: {e}")
        all_data.append(sub_data)

    return all_data
