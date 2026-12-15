"""
Unit tests for Eagle3 converter focusing on the specific fixes implemented.

Tests cover:
- Embeddings replacement with verifier embeddings
- Weight remapping from midlayer.* to layers.0.*
- Configuration compatibility (max_position_embeddings, rope_theta)
- Validation of the conversion process
"""

from unittest.mock import patch

import pytest
import torch

from speculators.convert.eagle.eagle3_converter import Eagle3Converter
from speculators.convert.utils import load_checkpoint_config


class TestEagle3ConverterFixes:
    """Test the specific fixes implemented in Eagle3 converter."""

    @pytest.fixture
    def sample_eagle3_config(self):
        """Sample Eagle3 configuration for testing."""
        return {
            "target_vocab_size": 128000,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "hidden_act": "silu",
            "max_position_embeddings": 2048,  # This will be maxed with verifier
            "initializer_range": 0.02,
            "rms_norm_eps": 1e-6,
            "attention_bias": False,
            "rope_theta": 10000.0,
            "mlp_bias": False,
        }

    @pytest.fixture
    def sample_eagle3_weights(self):
        """Sample Eagle3 weights with midlayer.* naming."""
        return {
            # Embeddings that should be replaced
            "embed_tokens.weight": torch.randn(128000, 4096),
            # Weights that should be remapped from midlayer.* to layers.0.*
            "midlayer.self_attn.q_proj.weight": torch.randn(4096, 4096),
            "midlayer.self_attn.k_proj.weight": torch.randn(1024, 4096),
            "midlayer.self_attn.v_proj.weight": torch.randn(1024, 4096),
            "midlayer.self_attn.o_proj.weight": torch.randn(4096, 4096),
            "midlayer.mlp.gate_proj.weight": torch.randn(11008, 4096),
            "midlayer.mlp.up_proj.weight": torch.randn(11008, 4096),
            "midlayer.mlp.down_proj.weight": torch.randn(4096, 11008),
            "midlayer.input_layernorm.weight": torch.randn(4096),
            "midlayer.post_attention_layernorm.weight": torch.randn(4096),
            # Other weights
            "t2d": torch.randn(128000, 4096),
        }

    @pytest.fixture
    def sample_verifier_config(self):
        """Sample verifier configuration."""
        return {
            "architectures": ["LlamaForCausalLM"],
            "max_position_embeddings": 131072,  # Should be maxed with Eagle3's 2048
            "rope_theta": 500000.0,
            "vocab_size": 128256,
        }

    @pytest.mark.sanity
    @patch(
        "speculators.convert.eagle.eagle3_converter.PretrainedConfig.get_config_dict"
    )
    def test_config_max_position_embeddings_logic(
        self, mock_get_config, sample_eagle3_config, sample_verifier_config
    ):
        """Test that max_position_embeddings uses max of Eagle3 and verifier."""
        mock_get_config.return_value = (sample_verifier_config, None)

        converter = Eagle3Converter()

        llama_config = converter._create_transformer_config_from_eagle(
            sample_eagle3_config, "meta-llama/Llama-3.1-8B-Instruct"
        )

        # Check that max_position_embeddings is the max of both values
        # Eagle3: 2048, Verifier: 131072, so should be 131072
        assert llama_config.max_position_embeddings == 131072

        # Check that other values come from Eagle3 config
        assert llama_config.hidden_size == 4096
        assert llama_config.num_attention_heads == 32
        # rope_theta comes from Eagle3 config, not verifier
        if hasattr(llama_config, "rope_parameters"):
            # Transformers v5
            assert llama_config.rope_parameters is not None
            assert llama_config.rope_parameters.get("rope_theta") == 10000.0
        else:
            assert llama_config.rope_theta == 10000.0

    @pytest.mark.sanity
    @patch(
        "speculators.convert.eagle.eagle3_converter.PretrainedConfig.get_config_dict"
    )
    def test_config_num_hidden_layers_from_config(
        self, mock_get_config, sample_eagle3_config
    ):
        """Test that num_hidden_layers is taken from eagle_config when present."""
        mock_get_config.return_value = ({}, None)
        converter = Eagle3Converter()

        # Add num_hidden_layers to the sample config
        sample_eagle3_config["num_hidden_layers"] = 3

        llama_config = converter._create_transformer_config_from_eagle(
            sample_eagle3_config, "meta-llama/Llama-3.1-8B-Instruct"
        )
        assert llama_config.num_hidden_layers == 3

    @pytest.mark.sanity
    @patch(
        "speculators.convert.eagle.eagle3_converter.PretrainedConfig.get_config_dict"
    )
    def test_config_num_hidden_layers_default(
        self, mock_get_config, sample_eagle3_config
    ):
        """Test that num_hidden_layers defaults to 1 when not in config."""
        mock_get_config.return_value = ({}, None)
        converter = Eagle3Converter()

        # Remove num_hidden_layers if present
        sample_eagle3_config.pop("num_hidden_layers", None)

        llama_config = converter._create_transformer_config_from_eagle(
            sample_eagle3_config, "meta-llama/Llama-3.1-8B-Instruct"
        )
        assert llama_config.num_hidden_layers == 1

    @pytest.mark.sanity
    @pytest.mark.parametrize("dtype_key", ["torch_dtype", "dtype"])
    @patch(
        "speculators.convert.eagle.eagle3_converter.PretrainedConfig.get_config_dict"
    )
    def test_config_dtype_from_either_key(
        self, mock_get_config, dtype_key, sample_eagle3_config
    ):
        """Checkpoints saved by newer transformers write ``dtype``, older ones
        ``torch_dtype``; both must set the dtype the weights are saved in."""
        mock_get_config.return_value = ({}, None)
        sample_eagle3_config[dtype_key] = "bfloat16"

        llama_config = Eagle3Converter()._create_transformer_config_from_eagle(
            sample_eagle3_config, "meta-llama/Llama-3.1-8B-Instruct"
        )
        # The dtype _save_converted_checkpoint casts the weights to.
        saved_dtype = getattr(llama_config, "dtype", None) or getattr(
            llama_config, "torch_dtype", None
        )
        assert saved_dtype == torch.bfloat16

    @pytest.mark.sanity
    @patch(
        "speculators.convert.eagle.eagle3_converter.PretrainedConfig.get_config_dict"
    )
    def test_config_fallback_when_verifier_unavailable(
        self, mock_get_config, sample_eagle3_config
    ):
        """Test fallback behavior when verifier config cannot be loaded."""
        mock_get_config.side_effect = Exception("Network error")

        converter = Eagle3Converter()

        # Should raise exception since method doesn't handle this gracefully
        with pytest.raises((RuntimeError, ValueError)):
            converter._create_transformer_config_from_eagle(
                sample_eagle3_config, "meta-llama/Llama-3.1-8B-Instruct"
            )

    @pytest.mark.sanity
    def test_converted_model_config_structure(self):
        """Test that the config structure created is valid for Eagle3Speculator."""
        converter = Eagle3Converter()

        eagle_config = {
            "target_vocab_size": 128000,
            "hidden_size": 4096,
            "draft_vocab_size": 32000,
        }

        with patch(
            "speculators.convert.eagle.eagle3_converter.PretrainedConfig.get_config_dict"
        ) as mock_config:
            mock_config.return_value = ({"max_position_embeddings": 131072}, None)

            config = converter._build_eagle3_speculator_config(
                eagle_config,
                "meta-llama/Llama-3.1-8B-Instruct",
                norm_before_residual=False,
            )

        # Verify config structure
        assert config.speculators_model_type == "eagle3"
        assert config.transformer_layer_config.hidden_size == 4096
        assert config.speculators_config.algorithm == "eagle3"
        assert (
            config.speculators_config.verifier.name_or_path
            == "meta-llama/Llama-3.1-8B-Instruct"
        )

    @pytest.mark.sanity
    def test_eagle_aux_hidden_state_layer_ids_parameter(self):
        """Test that eagle_aux_hidden_state_layer_ids parameter is properly handled."""
        converter = Eagle3Converter()

        eagle_config = {
            "target_vocab_size": 128000,
            "hidden_size": 4096,
            "draft_vocab_size": 32000,
        }

        with patch(
            "speculators.convert.eagle.eagle3_converter.PretrainedConfig.get_config_dict"
        ) as mock_config:
            mock_config.return_value = ({"max_position_embeddings": 131072}, None)

            # Test with None (default)
            config_none = converter._build_eagle3_speculator_config(
                eagle_config,
                "meta-llama/Llama-3.1-8B-Instruct",
                norm_before_residual=False,
            )
            assert config_none.eagle_aux_hidden_state_layer_ids is None

            # Test with specific layer IDs
            layer_ids = [1, 23, 44]
            config_with_ids = converter._build_eagle3_speculator_config(
                eagle_config,
                "meta-llama/Llama-3.1-8B-Instruct",
                norm_before_residual=False,
                eagle_aux_hidden_state_layer_ids=layer_ids,
            )
            assert config_with_ids.eagle_aux_hidden_state_layer_ids == layer_ids

    @pytest.mark.sanity
    def test_eagle_aux_hidden_state_layer_ids_in_config_serialization(self):
        """Test that eagle_aux_hidden_state_layer_ids is properly serialized."""
        converter = Eagle3Converter()

        eagle_config = {
            "target_vocab_size": 128000,
            "hidden_size": 4096,
            "draft_vocab_size": 32000,
        }

        with patch(
            "speculators.convert.eagle.eagle3_converter.PretrainedConfig.get_config_dict"
        ) as mock_config:
            mock_config.return_value = ({"max_position_embeddings": 131072}, None)

            layer_ids = [1, 23, 44]
            config = converter._build_eagle3_speculator_config(
                eagle_config,
                "meta-llama/Llama-3.1-8B-Instruct",
                norm_before_residual=False,
                eagle_aux_hidden_state_layer_ids=layer_ids,
            )

            # Test that the config can be serialized to dict
            config_dict = config.to_dict()
            assert "eagle_aux_hidden_state_layer_ids" in config_dict
            assert config_dict["eagle_aux_hidden_state_layer_ids"] == layer_ids

    @pytest.mark.sanity
    def test_nm_testing_2layer_eagle3_model_config(self, tmp_path):
        """Test that multi-layer conversion support."""
        converter = Eagle3Converter()

        # TODO: Use a real model in the future
        checkpoint_path = "nm-testing/testing-llama3.1.8b-2layer-eagle3"
        base_model = "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic"

        local_checkpoint_path = tmp_path / checkpoint_path.rsplit("/", maxsplit=1)[-1]
        converter.convert(
            checkpoint_path,
            local_checkpoint_path,
            base_model,
            norm_before_residual=False,
        )

        config = load_checkpoint_config(local_checkpoint_path)

        # Verify that num_hidden_layers is correctly set to 2
        assert config["transformer_layer_config"]["num_hidden_layers"] == 2


def _write_tiny_eagle3_checkpoint(path, extra_config, *, vocab_mapping=True):
    """Write a tiny SpecForge-style Eagle3 checkpoint (``midlayer.*`` keys)."""
    import json  # noqa: PLC0415

    from safetensors.torch import save_file  # noqa: PLC0415

    hidden, inter, vocab, draft_vocab = 32, 64, 128, 64
    path.mkdir(parents=True)
    config = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "num_hidden_layers": 1,
        "rms_norm_eps": 1e-5,
        "vocab_size": vocab,
        "torch_dtype": "float32",
        **extra_config,
    }
    (path / "config.json").write_text(json.dumps(config))
    weights = {
        "fc.weight": torch.randn(hidden, 3 * hidden),
        "norm.weight": torch.ones(hidden),
        "midlayer.hidden_norm.weight": torch.ones(hidden),
        "midlayer.input_layernorm.weight": torch.ones(hidden),
        "midlayer.post_attention_layernorm.weight": torch.ones(hidden),
        "midlayer.self_attn.q_proj.weight": torch.randn(32, 2 * hidden),
        "midlayer.self_attn.k_proj.weight": torch.randn(16, 2 * hidden),
        "midlayer.self_attn.v_proj.weight": torch.randn(16, 2 * hidden),
        "midlayer.self_attn.o_proj.weight": torch.randn(hidden, 32),
        "midlayer.mlp.gate_proj.weight": torch.randn(inter, hidden),
        "midlayer.mlp.up_proj.weight": torch.randn(inter, hidden),
        "midlayer.mlp.down_proj.weight": torch.randn(hidden, inter),
    }
    if vocab_mapping:
        t2d = torch.zeros(vocab, dtype=torch.bool)
        t2d[:draft_vocab] = True
        weights["t2d"] = t2d
        weights["d2t"] = torch.zeros(draft_vocab, dtype=torch.long)
        weights["lm_head.weight"] = torch.randn(draft_vocab, hidden)
    save_file(weights, str(path / "model.safetensors"))


@pytest.fixture
def tiny_verifier(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM  # noqa: PLC0415

    path = tmp_path / "verifier"
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            tie_word_embeddings=False,
        )
    ).save_pretrained(path)
    return path


@pytest.mark.sanity
@pytest.mark.parametrize(
    ("source_ids", "expected"),
    [
        # SpecForge / ModelOpt ids name the layer whose output is captured
        # (e.g. lmsys/EAGLE3-gpt-oss-120b-bf16 stores [1, 17, 33]).
        ([1, 3, 5], [2, 4, 6]),
        # Ids that already reach the final boundary are kept as-is.
        ([2, 4, 8], [2, 4, 8]),
        # Stream indexing with the embedding tap: max(ids) == num_layers, no +1.
        pytest.param([0, 4, 8], [0, 4, 8], id="stream-indexing"),
    ],
)
def test_convert_keeps_checkpoint_aux_layer_ids(
    tmp_path, tiny_verifier, source_ids, expected
):
    """The aux layers recorded in the source config survive conversion."""
    src = tmp_path / "eagle3"
    out = tmp_path / "converted"
    _write_tiny_eagle3_checkpoint(
        src,
        {
            "draft_vocab_size": 64,
            "eagle_config": {"eagle_aux_hidden_state_layer_ids": source_ids},
        },
    )

    Eagle3Converter().convert(src, out, base_model=str(tiny_verifier), validate=False)

    config = load_checkpoint_config(out)
    # Without the source ids the verifier default would be [2, 4, 5].
    assert config["eagle_aux_hidden_state_layer_ids"] == expected


@pytest.mark.sanity
def test_convert_explicit_aux_layer_ids_override_checkpoint(tmp_path, tiny_verifier):
    src = tmp_path / "eagle3"
    out = tmp_path / "converted"
    _write_tiny_eagle3_checkpoint(
        src,
        {
            "draft_vocab_size": 64,
            "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 3, 5]},
        },
    )

    Eagle3Converter().convert(
        src,
        out,
        base_model=str(tiny_verifier),
        validate=False,
        eagle_aux_hidden_state_layer_ids=[0, 2, 6],
    )

    assert load_checkpoint_config(out)["eagle_aux_hidden_state_layer_ids"] == [0, 2, 6]


@pytest.mark.sanity
@pytest.mark.parametrize(
    ("source_ids", "explicit_ids"),
    [
        # [1, 3, 9] becomes [2, 4, 10], past the 8-layer verifier.
        pytest.param([1, 3, 9], None, id="checkpoint"),
        pytest.param([1, 3, 5], [0, 2, 9], id="explicit"),
    ],
)
def test_convert_rejects_out_of_range_aux_layer_ids(
    tmp_path, tiny_verifier, source_ids, explicit_ids
):
    src = tmp_path / "eagle3"
    out = tmp_path / "converted"
    _write_tiny_eagle3_checkpoint(
        src,
        {
            "draft_vocab_size": 64,
            "eagle_config": {"eagle_aux_hidden_state_layer_ids": source_ids},
        },
    )

    with pytest.raises(ValueError, match=r"within \[0, 8\]"):
        Eagle3Converter().convert(
            src,
            out,
            base_model=str(tiny_verifier),
            validate=False,
            eagle_aux_hidden_state_layer_ids=explicit_ids,
        )
    assert not out.exists()
