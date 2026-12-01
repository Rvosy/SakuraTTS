"""Exercise the V5 preparation loader with PEFT's real merge and rank scaling."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class V5LoRATests(unittest.TestCase):
    def test_merges_adapter_into_base_before_export(self):
        try:
            import torch
            from peft import LoraConfig, get_peft_model
        except ImportError as error:
            raise unittest.SkipTest(str(error)) from error
        from sakuratts.prepare.sovits_checkpoint import load_checkpoint

        class Estimator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.to_q = torch.nn.Linear(4, 4)
                self.to_k = torch.nn.Linear(4, 4)
                self.to_v = torch.nn.Linear(4, 4)
                self.to_out = torch.nn.Sequential(torch.nn.Linear(4, 4))

        class Synthesizer(torch.nn.Module):
            def __init__(self, *_args, **_kwargs):
                super().__init__()
                self.cfm = Estimator()

        model = Synthesizer()
        rank = 2
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "s2Gv5dev.pth"
            adapter = root / "speaker.pth"
            config = {"model": {}, "data": {"filter_length": 2, "hop_length": 1, "n_speakers": 1},
                      "train": {"segment_size": 2}}
            torch.save({"weight": model.state_dict(), "config": config}, base)
            original = model.cfm.to_q.weight.detach().clone()
            targets = ["to_q", "to_k", "to_v", "to_out.0"]
            model.cfm = get_peft_model(model.cfm, LoraConfig(target_modules=targets, r=rank, lora_alpha=rank))
            with torch.no_grad():
                for key, tensor in model.named_parameters():
                    if ".lora_" in key:
                        tensor.fill_(0.25)
            torch.save({"weight": model.state_dict(), "config": config, "lora_rank": rank}, adapter)
            process = SimpleNamespace(get_sovits_version_from_path_fast=lambda p: ("v2", "v5dev", True),
                                      load_sovits_new=lambda p: torch.load(p, weights_only=True))
            classes = SimpleNamespace(SynthesizerTrn=Synthesizer, SynthesizerTrnV3=Synthesizer)
            with (
                patch.dict(sys.modules, {"module.models": classes, "process_ckpt": process}),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys, "dont_write_bytecode", True),
            ):
                loaded = load_checkpoint(adapter, root)
            # B@A for the two rank components contributes 2 * .25 * .25.
            torch.testing.assert_close(loaded.model.cfm.to_q.weight, original + 0.125)
            self.assertEqual(loaded.base_path, base)
            self.assertEqual(loaded.model_config["version"], "v5dev")
            self.assertIsInstance(loaded.model.cfm.to_q, torch.nn.Linear)
