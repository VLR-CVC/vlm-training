"""Tests for models/elliot_next (Prelude-Base dense Qwen3 decoder + C-RADIOv4-H vision tower)."""

import json
import os
from pathlib import Path

import pytest
import torch

from models.elliot_next import ElliotNextModel, RadioVisionEncoder
from models.qwen3_5.checkpoint import build_meta, materialize, state_dict_adapter
from models.vlm_init import load_text_weights, load_vision_weights
from train.flops_estimation import build_flops_model

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_QWEN = REPO_ROOT / "configs/models/elliot_next_prelude_cradiov4h.json"
# local HF snapshots (OpenEuroLLM Prelude-Base, nvidia/C-RADIOv4-H); tests that need them skip when unset
PRELUDE_DIR = Path(os.environ.get("PRELUDE_BASE_DIR") or "/nonexistent")
CRADIO_DIR = Path(os.environ.get("CRADIO_V4_H_DIR") or "/nonexistent")


@pytest.mark.parametrize("cfg_path", [CONFIG_QWEN])
@pytest.mark.parametrize("image_positions", ["mrope", "1d"])
def test_build_meta_and_flops(cfg_path, image_positions):
    model = build_meta(
        cfg_path, seq_len=4096, tp=1, enable_sp=False, image_positions=image_positions
    )
    assert isinstance(model, ElliotNextModel)
    assert isinstance(model.vision_encoder, RadioVisionEncoder)
    assert len(model.layers) == 36
    assert len(model.vision_encoder.layers) == 32
    assert model.vision_encoder.cls_token.shape == (10, 1280)
    # Prelude's TP padding: 262145 real tokens, 262272 rows
    assert model.tok_embeddings.weight.shape == (262272, 4096)
    assert model.lm_head.weight.shape == (262272, 4096)
    assert not model.enable_weight_tying

    hf_cfg = json.loads(cfg_path.read_text())
    flops = build_flops_model(hf_cfg)
    assert flops.dense_per_token > 0
    assert flops.vision_per_patch > 0


def test_tp_sharding_config():
    model = build_meta(CONFIG_QWEN, seq_len=2048, tp=4, enable_sp=True)
    assert isinstance(model, ElliotNextModel)
    assert "cls_token" in model.vision_encoder.config.sharding_config.state_shardings


def test_state_dict_adapter_roundtrip_tiny(tmp_path):
    cfg = json.loads(CONFIG_QWEN.read_text())
    cfg["text_config"]["num_hidden_layers"] = 2
    cfg["text_config"]["hidden_size"] = 256
    cfg["text_config"]["intermediate_size"] = 512
    cfg["text_config"]["num_attention_heads"] = 4
    cfg["text_config"]["num_key_value_heads"] = 2
    cfg["text_config"]["head_dim"] = 64
    cfg["text_config"]["vocab_size"] = 1024
    cfg["text_config"].pop("padded_vocab_size", None)
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [12, 10, 10]
    cfg["vision_config"]["depth"] = 2
    cfg["vision_config"]["hidden_size"] = 128
    cfg["vision_config"]["intermediate_size"] = 256
    cfg["vision_config"]["num_heads"] = 4
    cfg["vision_config"]["num_position_embeddings"] = 64
    cfg["vision_config"]["out_hidden_size"] = 256
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))

    model = build_meta(p, seq_len=256)
    materialize(model, "cpu")
    model.init_states(buffer_device=torch.device("cpu"))

    adapter = state_dict_adapter(model)(model.config)
    sd = model.state_dict()
    hf_sd = adapter.to_hf(sd)
    assert "model.visual.cls_token" in hf_sd
    rt = adapter.from_hf(hf_sd)
    assert set(rt.keys()) == set(sd.keys())
    for k in sd:
        assert torch.equal(sd[k], rt[k]), f"mismatch on {k}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tiny_multimodal_fwd_bwd_cuda(tmp_path):
    cfg = json.loads(CONFIG_QWEN.read_text())
    cfg["text_config"]["num_hidden_layers"] = 2
    cfg["text_config"]["hidden_size"] = 256
    cfg["text_config"]["intermediate_size"] = 512
    cfg["text_config"]["num_attention_heads"] = 4
    cfg["text_config"]["num_key_value_heads"] = 2
    cfg["text_config"]["head_dim"] = 64
    cfg["text_config"]["vocab_size"] = 1024
    cfg["text_config"].pop("padded_vocab_size", None)
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [12, 10, 10]
    cfg["vision_config"]["depth"] = 2
    cfg["vision_config"]["hidden_size"] = 128
    cfg["vision_config"]["intermediate_size"] = 256
    cfg["vision_config"]["num_heads"] = 4
    cfg["vision_config"]["num_position_embeddings"] = 64
    cfg["vision_config"]["out_hidden_size"] = 256
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))

    device = torch.device("cuda")
    model = build_meta(p, seq_len=128, image_positions="mrope")
    materialize(model, device)
    model.init_states(buffer_device=device)
    model = model.to(torch.bfloat16)

    # 1 image of grid (t=1, h=4, w=4) -> 16 raw patches -> 4 merged image tokens
    grid_thw = torch.tensor([[1, 4, 4]], device=device, dtype=torch.long)
    patch_dim = 3 * 2 * 16 * 16
    pixel_values = torch.randn(16, patch_dim, device=device, dtype=torch.bfloat16)

    tokens = torch.tensor([1, 5, 7, 7, 7, 7, 6, 42, 43, 2], device=device, dtype=torch.long)
    positions = torch.arange(tokens.shape[0], device=device, dtype=torch.long)
    mrope_positions = positions.unsqueeze(-1).expand(-1, 3).clone()
    labels = tokens.clone()

    inp, _, kwargs = model.preprocess_inputs(
        {
            "input": tokens,
            "labels": labels,
            "positions": positions,
            "mrope_positions": mrope_positions,
            "pixel_values": pixel_values,
            "grid_thw": grid_thw,
            "special_tokens": {"image_id": 7},
        }
    )
    logits = model(inp, **kwargs)
    assert logits.shape == (tokens.shape[0], 1024)
    assert torch.isfinite(logits).all()

    loss = logits.float().pow(2).mean()
    loss.backward()
    assert model.vision_encoder.cls_token.grad is not None
    assert torch.isfinite(model.vision_encoder.cls_token.grad).all()
    assert model.vision_encoder.patch_embed.weight.grad is not None
    assert model.layers["0"].attn.wq.weight.grad is not None


@pytest.mark.skipif(
    not (torch.cuda.is_available() and PRELUDE_DIR.is_dir() and CRADIO_DIR.is_dir()),
    reason="CUDA + local Prelude-Base & C-RADIOv4-H weights required",
)
def test_full_weight_load_and_forward_cuda():
    device = torch.device("cuda")
    model = build_meta(CONFIG_QWEN, seq_len=512, image_positions="mrope")
    materialize(model, "cpu")
    model.init_states(buffer_device=torch.device("cpu"))
    model = model.to(torch.bfloat16)

    load_text_weights(model, PRELUDE_DIR)
    load_vision_weights(model, CRADIO_DIR)
    model = model.to(device)
    model.eval()

    # 1 image (1, 16, 16) -> 256 raw patches -> 64 merged tokens
    grid_thw = torch.tensor([[1, 16, 16]], device=device, dtype=torch.long)
    pixel_values = torch.randn(256, 3 * 2 * 16 * 16, device=device, dtype=torch.bfloat16)
    tokens = torch.tensor([1, 5] + [7] * 64 + [6, 100, 200, 2], device=device, dtype=torch.long)
    positions = torch.arange(tokens.shape[0], device=device, dtype=torch.long)
    mrope_positions = positions.unsqueeze(-1).expand(-1, 3).clone()

    inp, _, kwargs = model.preprocess_inputs(
        {
            "input": tokens,
            "labels": tokens,
            "positions": positions,
            "mrope_positions": mrope_positions,
            "pixel_values": pixel_values,
            "grid_thw": grid_thw,
            "special_tokens": {"image_id": 7},
        }
    )
    with torch.no_grad():
        logits = model(inp, **kwargs)
    assert logits.shape == (tokens.shape[0], 262272)
    assert model.lm_head.weight[262145:].abs().sum() == 0  # padded rows zero
    assert model.lm_head.weight[:262145].abs().sum() > 0  # real rows loaded
    assert torch.isfinite(logits).all()


@pytest.mark.skipif(not PRELUDE_DIR.is_dir(), reason="local Prelude-Base tokenizer required")
def test_assistant_prefix_check():
    from data.task_encoder_factory import check_assistant_prefix
    from models.elliot_next.processor import build_elliot_next_processor

    processor = build_elliot_next_processor(PRELUDE_DIR)
    check_assistant_prefix(processor, "<start_of_turn>assistant\n")
    with pytest.raises(ValueError, match="assistant_prefix"):
        check_assistant_prefix(processor, "<|im_start|>assistant\n")  # the Qwen default


@pytest.mark.skipif(not PRELUDE_DIR.is_dir(), reason="local Prelude-Base tokenizer required")
def test_elliot_next_processor_image_video_and_mrope():
    from PIL import Image
    from transformers.video_utils import VideoMetadata

    from data.model_batch import fold_video_frames, mrope_positions
    from models.elliot_next import build_elliot_next_processor

    proc = build_elliot_next_processor(PRELUDE_DIR)
    assert proc.image_token == "<image_soft_token>" and proc.image_token_id == 7
    assert proc.video_token == "<unused_0>" and proc.video_token_id == 13
    assert proc.vision_start_token == "<start_of_image>" and proc.vision_start_token_id == 5
    assert proc.vision_end_token == "<end_of_image>" and proc.vision_end_token_id == 6

    # 1. Image sample
    img = Image.new("RGB", (64, 96), color=(128, 64, 32))
    msgs = [
        {
            "role": "user",
            "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe."}],
        },
        {"role": "assistant", "content": "A solid rectangle."},
    ]
    text = proc.apply_chat_template(msgs, tokenize=False)
    assert "<start_of_turn>user\n<start_of_image><image_soft_token><end_of_image>\nDescribe.<end_of_turn>" in text
    out = proc(text=[text], images=[img], padding=False, return_tensors="pt")
    ids = out["input_ids"][0]
    grid = out["image_grid_thw"]
    mpos = mrope_positions(
        ids,
        torch.tensor([0, ids.shape[0]], dtype=torch.int32),
        grid,
        image_token_id=7,
        video_token_id=13,
        spatial_merge_size=2,
    )
    img_mask = ids == 7
    assert int(img_mask.sum()) == int(grid.prod(-1).sum()) // 4
    # Text tokens have identical (t, h, w); image tokens have distinct 2D (h, w) coordinates
    assert torch.equal(mpos[~img_mask, 0], mpos[~img_mask, 1])
    assert torch.equal(mpos[~img_mask, 0], mpos[~img_mask, 2])
    assert not torch.equal(mpos[img_mask, 1], mpos[img_mask, 2])

    # 2. Video sample (4 frames -> 2 temporal patches -> folded + MRoPE)
    frames = [Image.new("RGB", (64, 64), color=(i * 40, 20, 20)) for i in range(4)]
    vmsgs = [
        {
            "role": "user",
            "content": [{"type": "video", "video": frames}, {"type": "text", "text": "What happens?"}],
        },
        {"role": "assistant", "content": "Colors shift."},
    ]
    vtext = proc.apply_chat_template(vmsgs, tokenize=False)
    vout = proc(
        text=[vtext],
        videos=[frames],
        video_metadata=[VideoMetadata(total_num_frames=4, fps=2.0, frames_indices=[0, 1, 2, 3])],
        do_sample_frames=False,
        padding=False,
        return_tensors="pt",
    )
    vids, vpix, vgrid = fold_video_frames(
        vout["input_ids"][0],
        None,
        None,
        vout["pixel_values_videos"],
        vout["video_grid_thw"],
        image_token_id=7,
        video_token_id=13,
    )
    assert not (vids == 13).any()
    assert vgrid.shape == (2, 3) and (vgrid[:, 0] == 1).all()
    vmpos = mrope_positions(
        vids,
        torch.tensor([0, vids.shape[0]], dtype=torch.int32),
        vgrid,
        image_token_id=7,
        video_token_id=13,
        spatial_merge_size=2,
    )
    vmask = vids == 7
    assert not torch.equal(vmpos[vmask, 1], vmpos[vmask, 2])
    # Second temporal patch has strictly larger temporal position than first
    first_t = vmpos[vmask, 0][0].item()
    last_t = vmpos[vmask, 0][-1].item()
    assert last_t > first_t


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mrope_vs_1d_effect_cuda(tmp_path):
    from data.model_batch import mrope_positions

    cfg = json.loads(CONFIG_QWEN.read_text())
    cfg["text_config"]["num_hidden_layers"] = 2
    cfg["text_config"]["hidden_size"] = 256
    cfg["text_config"]["intermediate_size"] = 512
    cfg["text_config"]["num_attention_heads"] = 4
    cfg["text_config"]["num_key_value_heads"] = 2
    cfg["text_config"]["head_dim"] = 64
    cfg["text_config"]["vocab_size"] = 1024
    cfg["text_config"].pop("padded_vocab_size", None)
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [12, 10, 10]
    cfg["vision_config"]["depth"] = 2
    cfg["vision_config"]["hidden_size"] = 128
    cfg["vision_config"]["intermediate_size"] = 256
    cfg["vision_config"]["num_heads"] = 4
    cfg["vision_config"]["num_position_embeddings"] = 64
    cfg["vision_config"]["out_hidden_size"] = 256
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))

    device = torch.device("cuda")
    m_mrope = build_meta(p, seq_len=128, image_positions="mrope")
    materialize(m_mrope, device)
    m_mrope.init_states(buffer_device=device)
    m_mrope = m_mrope.to(torch.bfloat16).eval()

    m_1d = build_meta(p, seq_len=128, image_positions="1d")
    materialize(m_1d, device)
    m_1d.load_state_dict(m_mrope.state_dict())
    m_1d = m_1d.to(torch.bfloat16).eval()

    # Text-only: MRoPE and 1D RoPE must be bit-identical
    txt = torch.tensor([1, 20, 30, 40, 50, 2], device=device)
    pos = torch.arange(txt.shape[0], device=device)
    mpos_txt = pos.unsqueeze(-1).expand(-1, 3)
    with torch.no_grad():
        i1, _, k1 = m_mrope.preprocess_inputs({"input": txt, "labels": txt, "positions": pos, "mrope_positions": mpos_txt})
        i2, _, k2 = m_1d.preprocess_inputs({"input": txt, "labels": txt, "positions": pos, "mrope_positions": mpos_txt})
        assert torch.equal(m_mrope(i1, **k1), m_1d(i2, **k2))

    # Image (1, 4, 4) -> 4 merged tokens: 3D MRoPE must differ from 1D RoPE
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
    toks = torch.tensor([1, 5, 7, 7, 7, 7, 6, 42, 2], dtype=torch.long)
    mpos_img = mrope_positions(
        toks, torch.tensor([0, toks.shape[0]], dtype=torch.int32), grid,
        image_token_id=7, video_token_id=13, spatial_merge_size=2,
    ).to(device)
    toks = toks.to(device)
    grid = grid.to(device)
    pix = torch.randn(16, 3 * 2 * 16 * 16, device=device, dtype=torch.bfloat16)
    pos_img = torch.arange(toks.shape[0], device=device)
    with torch.no_grad():
        i1, _, k1 = m_mrope.preprocess_inputs({
            "input": toks, "labels": toks, "positions": pos_img, "mrope_positions": mpos_img,
            "pixel_values": pix, "grid_thw": grid, "special_tokens": {"image_id": 7},
        })
        i2, _, k2 = m_1d.preprocess_inputs({
            "input": toks, "labels": toks, "positions": pos_img, "mrope_positions": mpos_img,
            "pixel_values": pix, "grid_thw": grid, "special_tokens": {"image_id": 7},
        })
        out_mrope = m_mrope(i1, **k1)
        out_1d = m_1d(i2, **k2)
        assert torch.isfinite(out_mrope).all()
        assert not torch.allclose(out_mrope, out_1d)


@pytest.mark.parametrize("interval", [1, 4])
def test_sliding_window_attention_pattern(tmp_path, interval):
    # Prelude-Base is all full attention (interval 1, the shipped config); 4 = 3 local : 1 global
    cfg = json.loads(CONFIG_QWEN.read_text())
    cfg["text_config"]["full_attention_interval"] = interval
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    model = build_meta(path, seq_len=4096, tp=1, enable_sp=False)
    windows = [layer.attn.inner_attention.window_size for layer in model.layers.values()]
    assert len(windows) == 36
    for i, w in enumerate(windows):
        expected = (-1, 0) if (i + 1) % interval == 0 else (4096, 0)
        assert w == expected, f"layer {i}: expected {expected}, got {w}"


def test_shipped_config_is_all_full_attention():
    assert json.loads(CONFIG_QWEN.read_text())["text_config"]["full_attention_interval"] == 1


def test_shipped_vocab_splits_across_tp():
    tc = json.loads(CONFIG_QWEN.read_text())["text_config"]
    assert tc["padded_vocab_size"] % 128 == 0 and tc["padded_vocab_size"] >= tc["vocab_size"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sliding_window_masking_and_bwd_cuda(tmp_path):
    cfg = json.loads(CONFIG_QWEN.read_text())
    cfg["text_config"]["num_hidden_layers"] = 1
    cfg["text_config"]["hidden_size"] = 256
    cfg["text_config"]["intermediate_size"] = 512
    cfg["text_config"]["num_attention_heads"] = 4
    cfg["text_config"]["num_key_value_heads"] = 2
    cfg["text_config"]["head_dim"] = 64
    cfg["text_config"]["vocab_size"] = 1024
    cfg["text_config"].pop("padded_vocab_size", None)
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [12, 10, 10]
    cfg["text_config"]["full_attention_interval"] = 4
    cfg["text_config"]["sliding_window"] = 4
    p_local = tmp_path / "local.json"
    p_local.write_text(json.dumps(cfg))

    cfg_global = json.loads(p_local.read_text())
    cfg_global["text_config"]["full_attention_interval"] = 1
    p_global = tmp_path / "global.json"
    p_global.write_text(json.dumps(cfg_global))

    device = torch.device("cuda")
    m_loc = build_meta(p_local, seq_len=64, with_vision=False)
    materialize(m_loc, device)
    m_loc.init_states(buffer_device=device)
    m_loc = m_loc.to(torch.bfloat16)
    assert m_loc.layers["0"].attn.inner_attention.window_size == (4, 0)

    m_glb = build_meta(p_global, seq_len=64, with_vision=False)
    materialize(m_glb, device)
    m_glb.load_state_dict(m_loc.state_dict())
    m_glb = m_glb.to(torch.bfloat16)
    assert m_glb.layers["0"].attn.inner_attention.window_size == (-1, 0)

    t1 = torch.arange(10, 26, device=device)
    t2 = t1.clone()
    t2[0] = 999  # perturb token 0; outside window=4 for token 15
    pos = torch.arange(16, device=device)

    with torch.no_grad():
        i1, _, k1 = m_loc.preprocess_inputs({"input": t1, "labels": t1, "positions": pos})
        i2, _, k2 = m_loc.preprocess_inputs({"input": t2, "labels": t2, "positions": pos})
        loc1, loc2 = m_loc(i1, **k1), m_loc(i2, **k2)
        assert torch.allclose(loc1[-1], loc2[-1], atol=0, rtol=0)

        g1, _, gk1 = m_glb.preprocess_inputs({"input": t1, "labels": t1, "positions": pos})
        g2, _, gk2 = m_glb.preprocess_inputs({"input": t2, "labels": t2, "positions": pos})
        glb1, glb2 = m_glb(g1, **gk1), m_glb(g2, **gk2)
        assert not torch.allclose(glb1[-1], glb2[-1])

    # Backward pass with sliding window
    i1, _, k1 = m_loc.preprocess_inputs({"input": t1, "labels": t1, "positions": pos})
    loss = m_loc(i1, **k1).float().pow(2).mean()
    loss.backward()
    assert m_loc.layers["0"].attn.wq.weight.grad is not None
    assert torch.isfinite(m_loc.layers["0"].attn.wq.weight.grad).all()




def test_deepstack_rejected(tmp_path):
    cfg = json.loads(CONFIG_QWEN.read_text())
    cfg["vision_config"]["deepstack_visual_indexes"] = [8]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="DeepStack"):
        build_meta(path, seq_len=512)


def test_non_varlen_attn_backend_rejected():
    with pytest.raises(NotImplementedError, match="varlen"):
        build_meta(CONFIG_QWEN, seq_len=512, attn_backend="flex")


def test_sliding_window_flops_discount():
    cfg_global = json.loads(CONFIG_QWEN.read_text())
    cfg_global["text_config"]["full_attention_interval"] = 1
    cfg_local = json.loads(CONFIG_QWEN.read_text())
    cfg_local["text_config"]["full_attention_interval"] = 4
    cfg_local["text_config"]["sliding_window"] = 4096

    f_global = build_flops_model(cfg_global)
    f_local = build_flops_model(cfg_local)
    assert f_global.local_text_attn_pair == 0.0
    assert f_local.local_text_attn_pair > 0.0

    # Short sequence (<= sliding_window): identical FLOPs
    short_pos = torch.arange(2048)
    assert torch.isclose(f_global.batch_flops(short_pos, None), f_local.batch_flops(short_pos, None))

    # Long sequence (> sliding_window): sliding window bills strictly fewer attention FLOPs
    long_pos = torch.arange(16384)
    assert f_local.batch_flops(long_pos, None) < f_global.batch_flops(long_pos, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_embeddings_in_path_matches_forward_cuda(tmp_path):
    cfg = json.loads(CONFIG_QWEN.read_text())
    cfg["text_config"]["num_hidden_layers"] = 2
    cfg["text_config"]["hidden_size"] = 256
    cfg["text_config"]["intermediate_size"] = 512
    cfg["text_config"]["num_attention_heads"] = 4
    cfg["text_config"]["num_key_value_heads"] = 2
    cfg["text_config"]["head_dim"] = 64
    cfg["text_config"]["vocab_size"] = 1024
    cfg["text_config"].pop("padded_vocab_size", None)
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [12, 10, 10]
    cfg["vision_config"]["depth"] = 2
    cfg["vision_config"]["hidden_size"] = 128
    cfg["vision_config"]["intermediate_size"] = 256
    cfg["vision_config"]["num_heads"] = 4
    cfg["vision_config"]["num_position_embeddings"] = 64
    cfg["vision_config"]["out_hidden_size"] = 256
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))

    device = torch.device("cuda")
    model = build_meta(p, seq_len=128, image_positions="mrope")
    materialize(model, device)
    model.init_states(buffer_device=device)
    model = model.to(torch.bfloat16).eval()

    grid = torch.tensor([[1, 4, 4]], device=device, dtype=torch.long)
    pix = torch.randn(16, 3 * 2 * 16 * 16, device=device, dtype=torch.bfloat16)
    toks = torch.tensor([1, 5, 7, 7, 7, 7, 6, 42, 2], device=device, dtype=torch.long)
    pos = torch.arange(toks.shape[0], device=device)
    mpos = pos.unsqueeze(-1).expand(-1, 3)

    with torch.no_grad():
        i1, _, k1 = model.preprocess_inputs({
            "input": toks, "labels": toks, "positions": pos, "mrope_positions": mpos,
            "pixel_values": pix, "grid_thw": grid, "special_tokens": {"image_id": 7},
        })
        out_direct = model(i1, **k1)

        x = model._prepare_multimodal_embeds(
            toks, pixel_values=pix, grid_thw=grid, special_tokens={"image_id": 7}
        )
        emb = model.tok_embeddings
        model.tok_embeddings = None
        try:
            i2, _, k2 = model.preprocess_inputs({
                "input": x, "labels": toks, "positions": pos, "mrope_positions": mpos,
            })
            out_cached = model(i2, **k2)
        finally:
            model.tok_embeddings = emb
    assert torch.equal(out_direct, out_cached)


def test_dcp_to_hf_writes_elliot_next_chat_template(tmp_path):
    import importlib.util
    import torch.distributed.checkpoint as dcp

    spec = importlib.util.spec_from_file_location("dcp_to_hf", REPO_ROOT / "utils/dcp_to_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    convert = mod.convert

    cfg = json.loads(CONFIG_QWEN.read_text())
    cfg["text_config"]["num_hidden_layers"] = 1
    cfg["text_config"]["hidden_size"] = 64
    cfg["text_config"]["intermediate_size"] = 128
    cfg["text_config"]["num_attention_heads"] = 4
    cfg["text_config"]["num_key_value_heads"] = 2
    cfg["text_config"]["head_dim"] = 16
    cfg["text_config"]["vocab_size"] = 128
    cfg["text_config"].pop("padded_vocab_size", None)
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [4, 2, 2]
    cfg["vision_config"]["depth"] = 1
    cfg["vision_config"]["hidden_size"] = 64
    cfg["vision_config"]["intermediate_size"] = 128
    cfg["vision_config"]["num_heads"] = 4
    cfg["vision_config"]["num_position_embeddings"] = 16
    cfg["vision_config"]["out_hidden_size"] = 64
    cfg["vision_config"]["merger_hidden_size"] = 128
    cfg_path = tmp_path / "elliot_next.json"
    cfg_path.write_text(json.dumps(cfg))

    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (base / "chat_template.jinja").write_text("<|im_start|>broken<|im_end|>")

    model = build_meta(cfg_path, seq_len=64)
    materialize(model, "cpu")
    model.init_states(buffer_device=torch.device("cpu"))
    ckpt = tmp_path / "ckpt"
    dcp.save({"model": model.state_dict()}, checkpoint_id=str(ckpt))

    out = tmp_path / "hf_out"
    convert(ckpt, base, out, cfg_path)
    tpl = (out / "chat_template.jinja").read_text()
    assert "<start_of_turn>" in tpl and "<start_of_image>" in tpl
    assert "<|im_start|>" not in tpl

