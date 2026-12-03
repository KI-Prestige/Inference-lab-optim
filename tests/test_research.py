import unittest
from benchmarks.architecture_analysis import analyze
from economics.cost_model import cost_per_million
from scripts.prepare_model import manifest,valid
from pathlib import Path
import tempfile,json

class ResearchTests(unittest.TestCase):
    def test_kv(self):
        a=analyze(dict(model_type='qwen3_moe',num_hidden_layers=48,hidden_size=2048,num_attention_heads=32,num_key_value_heads=4,head_dim=128))
        self.assertEqual(a['kv_cache_bytes_per_token'],98304)
    def test_cost(self):
        self.assertAlmostEqual(cost_per_million(6.72,1000),1.8666666667)
    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'config.json').write_text('{}'); (p/'model.safetensors').write_bytes(b'test fixture'); (p/'manifest.json').write_text(json.dumps(manifest(p)))
            self.assertTrue(valid(p)); (p/'model.safetensors').write_bytes(b'bad'); self.assertFalse(valid(p))

if __name__ == '__main__': unittest.main()
