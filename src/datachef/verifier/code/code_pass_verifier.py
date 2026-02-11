import subprocess

from pathlib import Path
from datetime import datetime
from typing import Tuple, List, Dict, Any, Optional
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed

from datachef.config import get_settings


class CodePassVerifier:
    def __init__(
        self,
        timeout: int = 300,
        verbose: bool = True,
        max_workers: int = 8,
        python_bin: Optional[str] = None,
    ):
        if not python_bin:
            settings = get_settings()
            python_bin = settings.code_verifier_python_bin
        self.python_bin = python_bin or self._default_python_bin()
        self.timeout = timeout
        self.verbose = verbose
        self.max_workers = max_workers
        self.lock = Lock()

    @staticmethod
    def _default_python_bin() -> str:
        import sys
        return sys.executable
    
    def safe_print(self, lines: List[str]):
        output = "\n".join(lines)
        if hasattr(self, 'lock'):
            with self.lock:
                print(output)
        else:
            print(output)
    
    def generate_report(self, results):
        if self.verbose:
            print("\n" + "=" * 60)
            print("📊 Execution report")
            print("=" * 60)
        
        total = results['total']
        success = results['success']
        failed = results['failed']
        success_rate = (success / total * 100) if total > 0 else 0
        
        if self.verbose:
            print(f"Total files: {total}")
            print(f"Success: {success}")
            print(f"Failed: {failed}")
            print(f"Success rate: {success_rate:.1f}%")
            
    def execute_code(self, code_file: Path) -> Tuple[bool, str, str]:
        """
        Excete single code_file
        
        Returns:
            (status, message, stdout)
        """
        try:
            work_dir = code_file.parent
            
            # make dir
            subprocess.run(
                [self.python_bin, "-c", "import os; os.makedirs('data/processed/', exist_ok=True)"],
                cwd=work_dir,
            )
            
            # execute
            result = subprocess.run(
                [self.python_bin, str(code_file.name)],
                cwd=work_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout
            )
            
            if result.returncode == 0:
                return True, "Execution succeeded", result.stdout
            else:
                return False, f"Execution failed with return code {result.returncode}", result.stderr
        
        except subprocess.TimeoutExpired:
            return False, f"Execution timed out (>{self.timeout}s)", ""
        except Exception as e:
            return False, f"Execution error: {str(e)}", ""
    
    def process_single_file(self, code_file: Path) -> Dict[str, Any]:
        
        # define output
        output_lines = []
        
        # define file_id
        try:
            file_id = str(code_file.relative_to(Path.cwd()))
        except Exception:
            try:
                file_id = code_file.parent.name 
            except Exception:
                file_id = str(code_file.resolve())
        
        output_lines.append(f"\nProcessing {file_id}...")
        output_lines.append("-" * 50)
        
        # check file
        if not code_file.exists():
            result = {
                'file_id': file_id,
                'file_path': str(code_file),
                'status': 'file_not_found',
                'execution_success': False,
                'error_message': 'File not found',
                'execution_message': 'File not found',
                'execution_output': '',
                'timestamp': datetime.now().isoformat()
            }
            output_lines.append(f"File not found: {code_file}")
            if self.verbose:
                self.safe_print(output_lines)
            return result
        
        # execute code
        exec_status, exec_message, exec_output = self.execute_code(code_file)
        output_lines.append(f"Execution Result: {'✅' if exec_status else '❌'} {exec_message}")
        if not exec_status and exec_output:
            output_lines.append("Failed output:")
            error_lines = exec_output.split('\n')
            for line in error_lines:
                if line.strip():
                    output_lines.append(f"  {line}")
        if self.verbose:
            self.safe_print(output_lines)
        result = {
            'file_id': file_id,
            'file_path': str(code_file),
            'status': 'success' if exec_status else 'failed',
            'execution_success': exec_status,
            'execution_message': exec_message,
            'execution_output': exec_output,
            'timestamp': datetime.now().isoformat()
        }
        return result
    
    def process(self, code_files: List[Path]) -> Dict[str, Any]:
        
        results = {
            "total": 0,
            "success": 0,
            "failed": 0,
            "details": []
        }
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # submit
            future_to_file = {
                executor.submit(self.process_single_file, code_file): code_file for code_file in code_files
            }
            # collect
            for future in as_completed(future_to_file):
                results['total'] += 1
                try:
                    result = future.result()
                    with self.lock:
                        results['details'].append(result)
                    if result['status'] == 'success':
                        results['success'] += 1
                    else:
                        results['failed'] += 1
                except Exception as e:
                    code_file = future_to_file[future]
                    if self.verbose:
                        with self.lock:
                            print(f"❌ Unexpected error processing {code_file}: {str(e)}")
                    with self.lock:
                        results['failed'] += 1
                        results['details'].append({
                            'file_id': str(code_file.relative_to(Path.cwd())),
                            'file_path': str(code_file),
                            'status': 'error',
                            'execution_success': False,
                            'execution_message': f"Unexpected error: {str(e)}",
                            'execution_output': "",
                            'timestamp': datetime.now().isoformat()
                        })
        # generate report
        self.generate_report(results)
        return results
    
    
