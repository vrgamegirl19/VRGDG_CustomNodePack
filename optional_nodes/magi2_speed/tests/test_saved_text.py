"""CPU tests with a stand-in for MAGI-2 (no model files, no graphics card)."""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

spec = importlib.util.spec_from_file_location("saved_text", Path(__file__).parents[1] / "saved_text.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)

LOG = {"built": 0, "closed": 0, "encoded": 0, "pictures": 0, "fail": False}


class FakeModel(torch.nn.Module):
    rope_deltas = None

    def get_image_features(self, pixels, grid, return_dict=True):
        LOG["pictures"] += 1
        return SimpleNamespace(pooler_output=(pixels.float() * 2,))

    get_video_features = get_image_features


class FakeEncoder:
    def __init__(self, **kwargs):
        LOG["built"] += 1
        self.model = FakeModel()

    @torch.inference_mode()
    def encode(self, prompt, groups):
        LOG["encoded"] += 1
        if LOG["fail"]:
            raise RuntimeError("stopped")
        total = torch.zeros(4, 8)
        if self.model.rope_deltas is not None:
            total += 1000
        for g in groups:
            if "image_path" in g:
                data = Path(g["image_path"]).read_bytes()[:32]
                pixels = torch.tensor(list(data), dtype=torch.float32).view(4, 8)
                total += self.model.get_image_features(pixels, torch.tensor([[1, 2, 2]])).pooler_output[0]
                self.model.rope_deltas = torch.ones(1)
        return (total + len(prompt)).to(torch.bfloat16)

    def close(self):
        LOG["closed"] += 1


class SavedText(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "tok").mkdir()
        (self.dir / "tok" / "config.json").write_text("{}")
        self.te = self.dir / "te.safetensors"
        self.te.write_bytes(b"x")
        self.a, self.b = self.dir / "a.png", self.dir / "b.png"
        self.a.write_bytes(bytes(range(32)))
        self.b.write_bytes(bytes(range(32, 64)))
        pipe = types.ModuleType("fake.backend.pipeline")
        pipe.__file__ = str(self.dir / "pipeline.py")
        pipe.ensure_magi2_imports = lambda c: None
        pipe.maybe_render_enhancer_json = lambda p: (p, False)
        pipe.normalize_r2v_tags = lambda p: p.replace("@Image1", "figure_1")
        pipe.find_tokenizer_dir = lambda *a: self.dir / "tok"
        pipe.get_device = lambda: torch.device("cpu")
        pipe.free_memory = lambda d, unload_models=True: None
        pipe.W4A8JointTextEncoder = FakeEncoder
        refs = types.ModuleType("fake.backend.native.references")
        refs.parse_groups = lambda g: g
        for n in ("fake", "fake.backend", "fake.backend.native"):
            sys.modules[n] = types.ModuleType(n)
            sys.modules[n].__path__ = []
        sys.modules[pipe.__name__], sys.modules[refs.__name__] = pipe, refs
        st.drop_kept_encoder()
        LOG.update(built=0, closed=0, encoded=0, pictures=0, fail=False)

    def tearDown(self):
        st.drop_kept_encoder()
        self.tmp.cleanup()

    def run_it(self, prompt="hi", groups=None, **kw):
        return st.encode_saved("fake", self.te, prompt, self.dir, self.dir / "saves", groups=groups, **kw)

    def img(self, *paths):
        return [{"image_path": str(p)} for p in paths]

    def test_same_prompt_survives_a_restart(self):
        first = self.run_it("@Image1 spins", self.img(self.a))
        st.drop_kept_encoder()
        again = self.run_it("@Image1 spins", self.img(self.a))
        self.assertEqual((LOG["built"], LOG["encoded"]), (1, 1))
        self.assertTrue(torch.equal(first["text"], again["text"]))
        self.assertEqual(again["text"].dtype, torch.bfloat16)
        self.assertEqual(again["prompt"], "figure_1 spins")

    def test_new_prompt_reuses_pictures_and_encoder(self):
        self.run_it("one", self.img(self.a, self.b))
        got = self.run_it("three", self.img(self.a, self.b))
        self.assertEqual((LOG["built"], LOG["encoded"], LOG["pictures"]), (1, 2, 2))
        fresh = self.run_it("three", self.img(self.a, self.b), encode_again=True)
        self.assertEqual(LOG["pictures"], 4)
        self.assertTrue(torch.equal(got["text"], fresh["text"]))

    def test_changes_make_a_new_encode(self):
        self.run_it("x", self.img(self.a, self.b))
        self.run_it("x", self.img(self.b, self.a))
        self.a.write_bytes(bytes(32))
        self.run_it("x", self.img(self.a, self.b))
        self.run_it("x")
        self.assertEqual(LOG["encoded"], 4)
        self.te.write_bytes(b"another")
        self.run_it("x")
        self.assertEqual((LOG["encoded"], LOG["built"]), (5, 2))

    def test_new_song_does_not_encode_again(self):
        self.run_it("x", self.img(self.a) + [{"audio_path": "one.wav"}])
        self.run_it("x", self.img(self.a) + [{"audio_path": "two.wav"}])
        self.assertEqual(LOG["encoded"], 1)

    def test_text_only_after_pictures_is_not_shifted(self):
        self.run_it("abc", self.img(self.a))
        self.assertEqual(float(self.run_it("abc")["text"][0, 0]), 3.0)

    def test_damaged_save_is_ignored(self):
        first = self.run_it("x")
        for p in (self.dir / "saves" / "prompts").iterdir():
            p.write_bytes(b"broken")
        self.assertTrue(torch.equal(first["text"], self.run_it("x")["text"]))
        self.assertEqual(LOG["encoded"], 2)

    def test_failure_drops_the_encoder_and_saves_nothing(self):
        LOG["fail"] = True
        with self.assertRaises(RuntimeError):
            self.run_it("x")
        self.assertEqual(LOG["closed"], 1)
        self.assertFalse((self.dir / "saves" / "prompts").exists())
        LOG["fail"] = False
        self.run_it("x")
        self.assertEqual(LOG["built"], 2)

    def test_keep_ready_off_frees_the_encoder(self):
        self.run_it("x", keep_ready=False)
        self.assertEqual(LOG["closed"], 1)


class FastPatches(unittest.TestCase):
    def test_same_as_the_real_patch_step(self):
        try:
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionPatchEmbed
        except ImportError:
            self.skipTest("this transformers has no Qwen3.5")

        embed = Qwen3_5VisionPatchEmbed(Qwen3_5VisionConfig()).requires_grad_(False)
        c = embed.proj
        x = torch.randn(40, c.in_channels * c.kernel_size[0] * c.kernel_size[1] * c.kernel_size[2])
        want = embed(x)
        self.assertTrue(st.fast_patches(SimpleNamespace(visual=SimpleNamespace(patch_embed=embed))))
        self.assertTrue(torch.allclose(embed(x), want, atol=1e-5))
        c.weight.data = c.weight.data * 2  # weights that arrive later are the ones used
        self.assertFalse(torch.allclose(embed(x), want, atol=1e-3))
        embed.to(torch.bfloat16)
        self.assertEqual(embed(x).dtype, torch.bfloat16)

    def test_leaves_other_models_alone(self):
        self.assertFalse(st.fast_patches(FakeModel()))


if __name__ == "__main__":
    unittest.main()
