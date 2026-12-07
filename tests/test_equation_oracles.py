"""Independent equation oracles: scalar math/loops, no production helper reuse.

Tiny CPU fixtures only. Gumbel noise replay matches the inspected PyTorch CPU
exponential sampler: E~Exp(1), U=exp(-E), G=-log(E)=-log(-log(U)).
This is a distributional equivalence, not a claim about the authors' RNG.
"""
import copy
import math
import unittest
from helpers import ROOT, TORCH, EVIDENCE, config


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def literal_slerp(a, b, w):
    theta = math.acos(max(-1.0, min(1.0, cosine(a, b))))
    return [(math.sin((1 - w) * theta) * x + math.sin(w * theta) * y)
            / math.sin(theta) for x, y in zip(a, b)]


def scalar_psm(phrases, patches, scale, bias):
    similarity = [[cosine(p, v) for v in patches] for p in phrases]
    unnormalized = [math.exp(sum(row)) for row in similarity]
    salience = [v / sum(unnormalized) for v in unnormalized]
    z = [sum(w * row[j] for w, row in zip(salience, similarity))
         for j in range(len(patches))]
    probability = [1 / (1 + math.exp(-(scale * v + bias))) for v in z]
    return similarity, salience, z, probability


def literal_compose(global_image, patches, text, mask, base=0.8, phi=0.4):
    kept = [v for v, m in zip(patches, mask) if m == 0]
    sims = [cosine(v, text) for v in kept]
    denominator = max(math.exp(s) for s in sims)
    weights = [base * (1 - math.exp(s) / denominator) for s in sims]
    local = [literal_slerp(v, text, w) for v, w in zip(kept, weights)]
    global_fused = literal_slerp(global_image, text, base)
    return [phi * sum(v[d] for v in local) / len(local) + (1 - phi) * g
            for d, g in enumerate(global_fused)]


@unittest.skipUnless(TORCH, "PyTorch unavailable")
class EquationOracles(unittest.TestCase):
    def test_eq01_02_spatial_sequences_independent_of_group_helper(self):
        import torch
        from diffmacco2.models.css import css_features
        class TraceEncoder:
            grid = 4
            def __init__(self):
                self.sequences = []
                self.tokens = torch.arange(2 * 17 * 3, dtype=torch.float64).reshape(2, 17, 3)
            def image_tokens(self, images):
                return self.tokens
            def encode_tokens(self, tokens):
                self.sequences.extend(tokens.tolist())
                # Position-sensitive fake CLS output, not mean pooling.
                return sum((i + 1) * tokens[:, i] for i in range(tokens.shape[1]))
        encoder = TraceEncoder()
        actual = css_features(encoder, torch.zeros(2, 3, 8, 8), size=2, chunk_size=3)
        expected, sequences = [], []
        for image in encoder.tokens.tolist():
            image_result = []
            for row in (0, 2):
                for col in (0, 2):
                    indices = [0] + [1 + 4 * r + c for r in range(row, row + 2)
                                     for c in range(col, col + 2)]
                    seq = [image[i] for i in indices]
                    sequences.append(seq)
                    image_result.append([sum((i + 1) * v[d] for i, v in enumerate(seq))
                                         for d in range(3)])
            expected.append(image_result)
        self.assertEqual(encoder.sequences, sequences)
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float64))

    def test_eq03_phrase_encoding_order_padding_and_gradient(self):
        import torch
        from diffmacco2.data.phrases import encode_phrase_batch
        words = [["girl", "at table"], ["reading book"]]
        seen = []
        def tokenize(texts):
            seen.extend(texts)
            return torch.tensor([[len(x), len(x.split())] for x in texts])
        factor = torch.tensor(2.0, requires_grad=True)
        features, valid = encode_phrase_batch(words, tokenize, lambda t: t.float() * factor, "cpu")
        self.assertEqual(seen, ["girl", "at table", "reading book"])
        self.assertEqual(valid.tolist(), [[True, True], [True, False]])
        self.assertEqual(features.tolist(), [[[8., 2.], [16., 4.]], [[24., 4.], [0., 0.]]])
        features.sum().backward()
        self.assertEqual(factor.grad.item(), 29.)

    def test_eq04_09_psm_scalar_oracle_actual_gumbel_and_st_derivative(self):
        import torch
        from diffmacco2.models.psm import PSM
        torch.random.default_generator.manual_seed(301)
        phrases = [[[2., 1., 0.], [0., 3., 1.], [90., 80., 70.]],
                   [[1., 0., 2.], [10., 30., 50.], [30., 20., 10.]]]
        patches = [[[1., 2., 3.], [-2., 1., 0.], [3., 1., -1.]],
                   [[0., 1., 2.], [1., -2., 1.], [3., 2., 0.]]]
        lengths = [2, 1]
        scale, bias, tau = 1.7, -0.3, 0.6
        refs = [scalar_psm(p[:n], v, scale, bias) for p, n, v in zip(phrases, lengths, patches)]
        model = PSM(scale, bias).double()
        # PSM constructor initializes FP32 scalars; set exact FP64 oracle values.
        with torch.no_grad():
            model.scale.fill_(scale)
            model.bias.fill_(bias)
        state = torch.get_rng_state()
        actual = model(torch.tensor(phrases, dtype=torch.float64),
                       torch.tensor(patches, dtype=torch.float64),
                       torch.tensor([[True, True, False], [True, False, False]]), tau)
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        exponential = torch.empty(2, 3, 2, dtype=torch.float64).exponential_()
        torch.set_rng_state(after)
        noise = [[[-math.log(e) for e in pair] for pair in row] for row in exponential.tolist()]
        hard, soft = [], []
        for row, (_, _, z, prob) in enumerate(refs):
            hard_row, soft_row = [], []
            for j, p in enumerate(prob):
                # Eq7-8 using scalar math, independent of F.gumbel_softmax.
                l0 = (math.log(p) + noise[row][j][0]) / tau
                l1 = (math.log(1 - p) + noise[row][j][1]) / tau
                y = 1 / (1 + math.exp(l1 - l0))
                soft_row.append(y)
                hard_row.append(float(l0 >= l1))
            hard.append(hard_row)
            soft.append(soft_row)
            n = lengths[row]
            torch.testing.assert_close(actual["similarity"][row, :n],
                                       torch.tensor(refs[row][0], dtype=torch.float64), rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(actual["salience"][row],
                                       torch.tensor(refs[row][1] + [0.] * (3 - n), dtype=torch.float64),
                                       rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(actual["probability"][row],
                                       torch.tensor(prob, dtype=torch.float64), rtol=1e-12, atol=1e-12)
        self.assertEqual(actual["mask"].tolist(), hard)
        self.assertEqual(set(sum(hard, [])), {0., 1.})
        cotangent = [[1., -0.7, 2.], [0.3, -1.2, 0.8]]
        (actual["mask"] * torch.tensor(cotangent, dtype=torch.float64)).sum().backward()
        db = sum(c * y * (1 - y) / tau for cs, ys in zip(cotangent, soft) for c, y in zip(cs, ys))
        ds = sum(c * y * (1 - y) * z / tau
                 for cs, ys, ref in zip(cotangent, soft, refs) for c, y, z in zip(cs, ys, ref[2]))
        self.assertAlmostEqual(model.bias.grad.item(), db, places=11)
        self.assertAlmostEqual(model.scale.grad.item(), ds, places=11)
        EVIDENCE["equation_psm"] = {"hard_mask": hard, "actual_gumbel_used": True,
                                  "scale_gradient_error": abs(ds - model.scale.grad.item()),
                                  "bias_gradient_error": abs(db - model.bias.grad.item())}

    def test_eq10_attention_scalar_oracle_and_positive_gate_derivative(self):
        import torch
        from diffmacco2.models.attention import gated_attention_weights
        scores = torch.tensor([[[[0.2, -0.6, 1.1], [0.4, 0.1, -0.9]]]], dtype=torch.float64, requires_grad=True)
        keep = torch.tensor([[1., 0.35, 0.8]], dtype=torch.float64, requires_grad=True)
        values = torch.tensor([[[[2., -1.], [0.5, 3.], [-2., 0.7]]]], dtype=torch.float64)
        actual = gated_attention_weights(scores, keep) @ values
        ref = (scores + keep.log()[:, None, None]).softmax(-1) @ values
        torch.testing.assert_close(actual, ref, rtol=1e-12, atol=1e-12)
        ga = torch.autograd.grad(actual.square().sum(), (scores, keep), retain_graph=True)
        gr = torch.autograd.grad(ref.square().sum(), (scores, keep))
        for a, b in zip(ga, gr):
            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-11)
        # Hard-mask oracle is a scalar sum over visible keys only.
        hard = torch.tensor([[1., 0., 1.]], dtype=torch.float64)
        expected = []
        for row in scores.detach()[0, 0].tolist():
            denom = sum(math.exp(row[k]) for k in (0, 2))
            expected.append([sum(math.exp(row[k]) * values[0, 0, k, d].item()
                                 for k in (0, 2)) / denom for d in range(2)])
        torch.testing.assert_close((gated_attention_weights(scores, hard) @ values)[0, 0],
                                   torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=1e-12)

    def test_eq11_masked_encoder_independent_multihead_reference(self):
        import torch
        from helpers import tiny_backbone
        from diffmacco2.models.masked_visual_encoder import masked_visual_features
        torch.random.default_generator.manual_seed(22)
        backbone = tiny_backbone().double()
        images = torch.randn(2, 3, 8, 8, dtype=torch.float64)
        mask = torch.tensor([[1., 0., 0., 1.], [1., 1., 1., 1.]], dtype=torch.float64)
        visibility = [[1.] + [1. - row[(r // 2) * 2 + c // 2] for r in range(4) for c in range(4)]
                      for row in mask.tolist()]
        keep = torch.tensor(visibility, dtype=torch.float64)
        visual = backbone.clip.visual
        patches = visual.conv1(images).flatten(2).transpose(1, 2)
        tokens = torch.cat([visual.class_embedding[None, None].expand(2, 1, -1), patches], 1)
        x = visual.ln_pre(tokens + visual.positional_embedding).transpose(0, 1)
        # Use native MHA with logarithmic additive bias, not production masked_block.
        bias = keep.log()[:, None, None, :].expand(2, 2, 17, 17).reshape(4, 17, 17)
        for block in visual.transformer.resblocks:
            n = block.ln_1(x)
            x = x + block.ls_1(block.attn(n, n, n, attn_mask=bias, need_weights=False)[0])
            x = x + block.ls_2(block.mlp(block.ln_2(x)))
        expected = visual.ln_post(x[0]) @ visual.proj
        actual = masked_visual_features(backbone, images, mask, size=2)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_eq12_15_raw_slerp_oracle_and_old_normalized_difference(self):
        import torch
        from diffmacco2.models.dac import slerp
        a, b, w = [2., 0., 0.], [0., 3., 0.], 0.4
        expected = literal_slerp(a, b, w)
        actual = slerp(torch.tensor([a], dtype=torch.float64), torch.tensor([b], dtype=torch.float64), w)[0]
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=1e-12)
        old = literal_slerp([1., 0., 0.], [0., 1., 0.], w)
        delta = max(abs(x - y) for x, y in zip(actual.tolist(), old))
        self.assertGreater(delta, 1.)
        EVIDENCE["slerp_revision_comparison"] = {"raw_features": actual.tolist(), "old_unit_features": old,
                                              "max_absolute_difference": delta}
        torch.random.default_generator.manual_seed(75)
        a = (torch.randn(3, 5, dtype=torch.float64) * 2).requires_grad_()
        b = (torch.randn(3, 5, dtype=torch.float64) * 4).requires_grad_()
        w = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(slerp, (a, b, w)))
        # General non-orthogonal inputs, independent scalar reference.
        expected = [literal_slerp(x, y, z) for x, y, z in zip(a.tolist(), b.tolist(), w.tolist())]
        torch.testing.assert_close(slerp(a, b, w), torch.tensor(expected, dtype=torch.float64), rtol=1e-11, atol=1e-11)

    def test_eq13_16_dac_full_scalar_oracle_and_preserved_maximum(self):
        import torch
        from diffmacco2.models.dac import compose, adaptive_weights
        g, t = [[2., 1., 0.], [1., -2., 3.]], [[0., 3., 1.], [2., 1., 0.]]
        v = [[[0.1, 3., 1.], [2., 0., 1.], [-1., 2., 1.]],
             [[3., 2., 1.], [1., -1., 2.], [1., 0., 4.]]]
        masks = [[1., 0., 0.], [0., 1., 0.]]
        tensors = [torch.tensor(x, dtype=torch.float64) for x in (g, v, t, masks)]
        actual = compose(*tensors)
        expected = [literal_compose(a, b, c, d) for a, b, c, d in zip(g, v, t, masks)]
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float64), rtol=1e-11, atol=1e-11)
        # The most aligned region is removed; it MUST NOT set the max.
        sim = torch.tensor([[0.99, 0.2, -0.4]], dtype=torch.float64)
        weights = adaptive_weights(sim, torch.tensor([[False, True, True]]))
        self.assertEqual(weights[0, 1].item(), 0.)
        self.assertAlmostEqual(weights[0, 2].item(), 0.8 * (1 - math.exp(-0.4) / math.exp(0.2)), places=12)
        inference = compose(*tensors[:3])
        expected = [literal_compose(a, b, c, [0.] * 3) for a, b, c in zip(g, v, t)]
        torch.testing.assert_close(inference, torch.tensor(expected, dtype=torch.float64), rtol=1e-11, atol=1e-11)

    def test_eq17_20_independent_losses_and_batch_reductions(self):
        import torch
        from diffmacco2.models.losses import all_losses
        q, target = [[2., 1., 0.], [0., 1., 3.]], [[3., 0., 1.], [1., 2., 0.]]
        similarity = [[[0.9, 0.2, -0.1], [0.3, -0.2, 0.8]],
                      [[0.1, -0.5, 0.4], [0.7, 0.9, -0.3]]]
        salience, mask, tau, rho = [[0.8, 0.2], [0.3, 0.7]], [[1., 0., 0.], [1., 1., 0.]], 0.4, 0.7
        align = -sum(math.log(math.exp(cosine(x, target[i]) / tau)
                             / sum(math.exp(cosine(x, y) / tau) for y in target))
                     for i, x in enumerate(q)) / 2
        diff_terms = []
        for s, w, m in zip(similarity, salience, mask):
            k = max(range(len(w)), key=w.__getitem__)
            removed = [s[k][j] for j, flag in enumerate(m) if flag]
            diff_terms.append(-sum(removed) / len(removed))
        difference = sum(diff_terms) / 2
        ratio = sum((sum(m) / len(m) - rho) ** 2 for m in mask) / 2
        psm = {k: torch.tensor(v, dtype=torch.float64) for k, v in
               [("similarity", similarity), ("salience", salience), ("mask", mask)]}
        actual = all_losses(torch.tensor(q, dtype=torch.float64), torch.tensor(target, dtype=torch.float64), psm, tau, rho)
        expected = {"L_align": align, "L_diff": difference, "L_ratio": ratio, "L_total": align + difference + ratio}
        for key, value in expected.items():
            self.assertAlmostEqual(actual[key].item(), value, places=12)
        EVIDENCE["equation_losses"] = expected

    def test_actual_gumbel_alignment_gradient_through_encoder_only(self):
        import torch
        from helpers import tiny_backbone
        from diffmacco2.models.psm import PSM
        from diffmacco2.models.masked_visual_encoder import masked_visual_features
        from diffmacco2.models.dac import compose
        from diffmacco2.models.losses import alignment_loss
        torch.random.default_generator.manual_seed(17)
        b = tiny_backbone().double().requires_grad_(False)
        psm = PSM().double()
        images = torch.randn(3, 3, 8, 8, dtype=torch.float64)
        local = torch.randn(3, 4, 8, dtype=torch.float64)
        phrases = torch.randn(3, 2, 8, dtype=torch.float64)
        text = torch.randn(3, 8, dtype=torch.float64)
        selection = psm(phrases, local, torch.ones(3, 2, dtype=torch.bool), 0.8)
        mask = selection["mask"]
        mask.retain_grad()
        self.assertEqual(set(mask.detach().flatten().tolist()), {0., 1.})
        differentiated = masked_visual_features(b, images, mask, size=2)
        # Isolate attention route: DAC does NOT receive the mask; no ratio/diff.
        loss = alignment_loss(compose(differentiated, local, text), b.encode_image(images).detach(), 0.8)
        loss.backward()
        for p in psm.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().item(), 1e-10)
        removed_gradient = mask.grad[mask.detach() == 1].abs().max().item()
        self.assertGreater(removed_gradient, 1e-10)
        self.assertTrue(all(p.grad is None for p in b.parameters()))
        EVIDENCE["actual_gumbel_alignment"] = {"mocked": False, "bias_gradient": psm.bias.grad.item(),
            "scale_gradient": psm.scale.grad.item(), "removed_mask_gradient_max": removed_gradient}

    def test_slerp_and_empty_mask_explicit_policies(self):
        import torch
        from diffmacco2.models.dac import slerp, compose
        from diffmacco2.models.losses import difference_loss
        a = torch.tensor([[2., 0., 0.]], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([[3., 0., 0.]], dtype=torch.float64, requires_grad=True)
        parallel = slerp(a, b, 0.4)
        torch.testing.assert_close(parallel, torch.tensor([[2.4, 0., 0.]], dtype=torch.float64))
        parallel.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())
        for other in (-b.detach(), torch.tensor([[-3., 1e-5, 0.]], dtype=torch.float64)):
            with self.assertRaisesRegex(ValueError, "antipodal"):
                slerp(a, other, 0.4)
            torch.testing.assert_close(slerp(a, other, 0), a)
            torch.testing.assert_close(slerp(a, other, 1), other)
        with self.assertRaises(ValueError):
            slerp(a, torch.zeros_like(a), 0.4)
        t = torch.tensor([[0., 3., 1.]], dtype=torch.float64)
        expected = literal_slerp(a[0].tolist(), t[0].tolist(), 0.8)
        result = compose(a, b[:, None].expand(-1, 3, -1), t, torch.ones(1, 3))
        torch.testing.assert_close(result[0], torch.tensor(expected, dtype=torch.float64))
        mask = torch.zeros(2, 3, requires_grad=True)
        loss = difference_loss(torch.ones(2, 2, 3), torch.tensor([[1., 0.], [0., 1.]]), mask)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertEqual(mask.grad.abs().sum().item(), 0.)

    def test_eq18_target_is_not_detached(self):
        import torch
        from diffmacco2.models.losses import alignment_loss
        q = torch.tensor([[2., 1.], [1., -3.]], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[3., 1.], [-1., 2.]], dtype=torch.float64, requires_grad=True)
        alignment_loss(q, target, 0.4).backward()
        for grad in (q.grad, target.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_published_ft_scope_with_24_tiny_visual_blocks(self):
        import torch
        from helpers import tiny_backbone
        from diffmacco2.backbones.clip_l14 import configure_finetuning
        model = tiny_backbone().clip
        # Only layer counts match L/14: scalar blocks keep this a tiny fixture.
        model.visual.transformer.resblocks = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(24)])
        model.transformer.resblocks = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(12)])
        configure_finetuning(model, config()["finetune"])
        for name, parameter in model.named_parameters():
            if name.startswith("visual.transformer.resblocks."):
                expected = int(name.split(".")[3]) >= 12
            else:
                expected = name.startswith("transformer.resblocks.")
            self.assertEqual(parameter.requires_grad, expected, name)


class PaperConfigOracles(unittest.TestCase):
    def test_published_defaults_and_all_noninitialization_leaves(self):
        from diffmacco2.utils.config import load_config, assert_config_parity
        a, b = config(), load_config(ROOT / "configs/diffcomp_macco_l14.yaml")
        assert_config_parity(a, b)
        self.assertEqual((a["css"]["size"], a["psm"]["rho"], a["dac"]["rho_base"], a["dac"]["phi"]), (4, 0.7, 0.8, 0.4))
        self.assertEqual((a["training"]["epochs"], a["training"]["batch_size"], a["training"]["lr"], a["training"]["weight_decay"]),
                         (10, 64, 1e-6, 5e-5))
        self.assertEqual((a["finetune"]["visual_blocks"], a["finetune"]["text_blocks"]), (12, 12))
        allowed = {("backbone", k) for k in ("source", "checkpoint", "identifier", "sha256", "ignored_checkpoint_prefixes")}
        allowed.add(("runtime", "output_dir"))
        def leaves(value, prefix=()):
            for key, item in value.items():
                if isinstance(item, dict):
                    yield from leaves(item, prefix + (key,))
                else:
                    yield prefix + (key,), item
        checked = 0
        for keys, value in leaves(a):
            changed = copy.deepcopy(b)
            node = changed
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = not value if isinstance(value, bool) else (
                value + 1 if isinstance(value, (int, float)) else "different")
            with self.subTest(field=".".join(keys)):
                if keys in allowed:
                    assert_config_parity(a, changed)
                else:
                    with self.assertRaises(ValueError):
                        assert_config_parity(a, changed)
                    checked += 1
        EVIDENCE["equation_config_parity"] = {"protected_leaves": checked,
                                           "allowed_differences": [".".join(k) for k in sorted(allowed)]}

    def test_choice_and_legacy_revision_guards(self):
        from diffmacco2.utils.config import validate_config
        a = config()
        for key in a["paper_choices"]:
            changed = copy.deepcopy(a)
            changed["paper_choices"][key] = "unsupported"
            with self.subTest(choice=key), self.assertRaisesRegex(ValueError, "paper_choices"):
                validate_config(changed)
        for revision in (1, 2):
            changed = copy.deepcopy(a)
            changed["implementation_revision"] = revision
            with self.assertRaisesRegex(ValueError, "revision=3"):
                validate_config(changed)
