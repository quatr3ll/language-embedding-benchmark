#!/usr/bin/env python3
"""Test the suite wrapper with fake services/GPU/encoder; no real workloads."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class WrapperTests(unittest.TestCase):
    def test_six_models_continue_after_failure_and_never_restart_services(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = root / 'tools'
            tools.mkdir()
            trace = root / 'trace'
            commands = {
                'systemctl': '#!/usr/bin/env bash\nprintf "service %s\\n" "$*" >> "$TRACE"\n',
                'nvidia-smi': '#!/usr/bin/env bash\nprintf "240, 12288\\n"\n',
                'fake-python': '''#!/usr/bin/env bash
while (($#)); do
    case "$1" in
        --model) model=$2; shift 2;;
        --out) out=$2; shift 2;;
        *) shift;;
    esac
done
printf 'model %s\n' "$model" >> "$TRACE"
mkdir "$out"
[[ "$model" != bge ]]
''',
            }
            for name, text in commands.items():
                path = tools / name
                path.write_text(text)
                path.chmod(0o755)
            env = dict(os.environ, PATH=str(tools) + ':' + os.environ['PATH'], TRACE=str(trace),
                       EMBED_PYTHON=str(tools / 'fake-python'), RUBQ_OUTPUT_PARENT=str(root),
                       STOP_UNITS='one.service two.service')
            proc = subprocess.run(['/usr/bin/bash', str(Path(__file__).with_name('run-rubq-gpu.sh'))],
                                  env=env, capture_output=True, text=True, timeout=20, cwd='/')
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertEqual(trace.read_text().splitlines(), [
                'service --user stop one.service two.service',
                'model granite', 'model harrier', 'model gemma', 'model e5', 'model bge', 'model qwen-embedding'])
            outputs = list(root.glob('rubq-dense-512-*'))
            self.assertEqual(len(outputs), 1)
            self.assertEqual((outputs[0] / 'suite-exit-code.txt').read_text(), '1\n')
            self.assertIn('Suite exited with status 1', proc.stdout)


if __name__ == '__main__': unittest.main()
