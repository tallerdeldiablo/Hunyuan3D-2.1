"""CPU-only regression checks for the modified source."""
import ast
import os
from pathlib import Path
import random
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

def parse(path):
    return ast.parse((ROOT / path).read_text(encoding="utf-8"))

def run_nodes(nodes, scope):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<regression>", "exec"), scope)

class StabilityTests(unittest.TestCase):
    def test_default_config(self):
        path = ROOT / "hy3dpaint/textureGenPipeline.py"
        tree = parse("hy3dpaint/textureGenPipeline.py")
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Hunyuan3DPaintConfig")
        scope = {"Path": Path, "__file__": str(path)}
        run_nodes([cls], scope)
        config = scope["Hunyuan3DPaintConfig"]()
        self.assertEqual(config.max_selected_view_num, 6)
        self.assertEqual(config.resolution, 512)
        self.assertTrue(Path(config.realesrgan_ckpt_path).is_absolute())

    def test_random_seed(self):
        tree = parse("gradio_app.py")
        seed = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MAX_SEED" for t in n.targets))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "randomize_seed_fn")
        scope = {"random": random}
        run_nodes([seed, fn], scope)
        self.assertIsInstance(scope["MAX_SEED"], int)
        self.assertEqual(scope["randomize_seed_fn"](12, False), 12)
        self.assertTrue(0 <= scope["randomize_seed_fn"](12, True) <= scope["MAX_SEED"])

    def test_all_views_resized(self):
        tree = parse("hy3dpaint/textureGenPipeline.py")
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Hunyuan3DPaintPipeline")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
        loop = next(n for n in fn.body if isinstance(n, ast.For) and ".resize(" in ast.unparse(n) and "enhance_images" in ast.unparse(n))
        class Image:
            def resize(self, size):
                return size
        from types import SimpleNamespace
        scope = {"enhance_images": {key: [Image() for _ in range(6)] for key in ("albedo", "mr")}, "self": SimpleNamespace(config=SimpleNamespace(render_size=32))}
        run_nodes([loop], scope)
        for views in scope["enhance_images"].values():
            self.assertEqual(views, [(32, 32)] * 6)

if __name__ == "__main__":
    unittest.main()
